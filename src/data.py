import json
import math
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np
from datasets import Dataset
from scipy import stats as scipy_stats

import src.config as config


def format_sample(input_text: str, output_text: str) -> str:
    return f"<|user|>\n{input_text}<|end|>\n<|assistant|>\n{output_text}<|end|>"


@dataclass(frozen=True)
class LengthFilterStats:
    normalization_divisor: float
    boxcox_lambda: float
    transformed_median: float
    transformed_mad: float
    lower_bound: float
    upper_bound: float


def load_dataset(path: str | None = None) -> Dataset:
    """
    Load a JSONL dataset and construct the `text` field expected by SFTTrainer.

    Preconditions:
        Each row must be a JSON object with `input_text` and `output_text`.

    Failure modes:
        Raises ValueError when a row is not an object or required fields are missing.
    """
    target_path = path or config.DATASET_PATH
    input_texts: list[str] = []
    output_texts: list[str] = []
    texts: list[str] = []

    with open(target_path, "r", encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} is not a JSON object.")
            if "input_text" not in record or "output_text" not in record:
                raise ValueError(f"Line {line_number} must include input_text and output_text.")

            input_text = str(record["input_text"])
            output_text = str(record["output_text"])
            input_texts.append(input_text)
            output_texts.append(output_text)
            texts.append(format_sample(input_text, output_text))

    return Dataset.from_dict(
        {
            "input_text": input_texts,
            "output_text": output_texts,
            "text": texts,
        }
    )


def split_dataset(dataset: Dataset, eval_fraction: float = 0.1, seed: int = 42) -> Tuple[Dataset, Dataset]:
    if eval_fraction <= 0:
        return dataset, dataset.select([])
    if len(dataset) <= 1:
        return dataset, dataset.select([])
    split = dataset.train_test_split(test_size=eval_fraction, seed=seed)
    return split["train"], split["test"]


def sample_fraction(dataset: Dataset, fraction: float = 0.1, seed: int = 42) -> Dataset:
    if fraction <= 0 or fraction > 1:
        raise ValueError("fraction must be in the range (0, 1].")
    if len(dataset) == 0 or fraction >= 1:
        return dataset
    sample_size = min(len(dataset), max(1, math.ceil(len(dataset) * fraction)))
    return dataset.shuffle(seed=seed).select(range(sample_size))


def quick_subset(dataset: Dataset, num_samples: int = 10, seed: int = 42) -> Dataset:
    if num_samples >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(num_samples))


def _log_normalize_lengths(
    lengths: Sequence[int],
    normalization_divisor: float | None = None,
) -> Tuple[np.ndarray, float]:
    array = np.asarray(lengths, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot normalize an empty length sequence.")
    if np.any(array <= 0):
        raise ValueError("Token lengths must be strictly positive for log normalization.")

    log_lengths = np.log(array)
    divisor = normalization_divisor
    if divisor is None:
        divisor = float(np.median(log_lengths))
    if divisor <= 0:
        divisor = 1.0

    normalized = log_lengths / divisor
    normalized = np.clip(normalized, 1e-6, None)
    return normalized, float(divisor)


def fit_length_filter(lengths: Sequence[int]) -> LengthFilterStats:
    normalized_lengths, normalization_divisor = _log_normalize_lengths(lengths)
    transformed_lengths, boxcox_lambda = scipy_stats.boxcox(normalized_lengths)
    transformed_median = float(np.median(transformed_lengths))
    transformed_mad = float(np.median(np.abs(transformed_lengths - transformed_median)))
    lower_bound = transformed_median - (config.LENGTH_MAD_RANGE * transformed_mad)
    upper_bound = transformed_median + (config.LENGTH_MAD_RANGE * transformed_mad)
    return LengthFilterStats(
        normalization_divisor=normalization_divisor,
        boxcox_lambda=float(boxcox_lambda),
        transformed_median=transformed_median,
        transformed_mad=transformed_mad,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    )


def transform_lengths(
    lengths: Sequence[int],
    filter_stats: LengthFilterStats,
) -> np.ndarray:
    normalized_lengths, _ = _log_normalize_lengths(
        lengths,
        normalization_divisor=filter_stats.normalization_divisor,
    )
    return np.asarray(
        scipy_stats.boxcox(normalized_lengths, lmbda=filter_stats.boxcox_lambda),
        dtype=float,
    )


def assign_length_partition(
    transformed_length: float,
    filter_stats: LengthFilterStats,
    partition_count: int = config.LENGTH_PARTITIONS,
) -> int:
    if partition_count <= 0:
        raise ValueError("partition_count must be positive.")
    if transformed_length < filter_stats.lower_bound or transformed_length >= filter_stats.upper_bound:
        return -1
    if filter_stats.transformed_mad == 0 or filter_stats.upper_bound == filter_stats.lower_bound:
        return 0
    if partition_count != 4:
        raise ValueError("This batching policy requires exactly 4 MAD partitions.")

    lower_bound = filter_stats.lower_bound
    median = filter_stats.transformed_median
    mad = filter_stats.transformed_mad
    upper_bound = filter_stats.upper_bound

    if lower_bound <= transformed_length < (median - mad):
        return 0
    if (median - mad) < transformed_length < median:
        return 1
    if median < transformed_length < (median + mad):
        return 2
    if (median + mad) < transformed_length < upper_bound:
        return 3
    return -1


def build_length_filtered_dataset(
    dataset: Dataset,
    tokenizer,
    max_seq_length: int = config.MAX_SEQ_LENGTH,
    filter_stats: LengthFilterStats | None = None,
    skip_filter: bool = False,
) -> Tuple[Dataset, LengthFilterStats]:
    if len(dataset) == 0:
        raise ValueError("Cannot length-filter an empty dataset.")

    text_list = [record.get("text") or record.get("input_text") for record in dataset]

    encoded = tokenizer(
        text_list,
        add_special_tokens=True,
        truncation=True,
        padding=False,
        max_length=max_seq_length,
        return_attention_mask=True,
    )
    input_ids = encoded["input_ids"]
    attention_masks = encoded["attention_mask"]
    token_lengths = [len(ids) for ids in input_ids]

    stats = filter_stats or fit_length_filter(token_lengths)
    
    if skip_filter:
        # Use all samples without length filtering
        keep_indices = list(range(len(token_lengths)))
    else:
        transformed_lengths = transform_lengths(token_lengths, stats)
        partitions = [
            assign_length_partition(float(value), stats, partition_count=config.LENGTH_PARTITIONS)
            for value in transformed_lengths
        ]
        keep_indices = [index for index, partition in enumerate(partitions) if partition >= 0]
        if not keep_indices:
            raise ValueError("Length filtering removed every sample from the dataset.")

    return (
        Dataset.from_dict(
            {
                "input_ids": [input_ids[index] for index in keep_indices],
                "attention_mask": [attention_masks[index] for index in keep_indices],
                "length": [token_lengths[index] for index in keep_indices],
                "length_partition": [0] * len(keep_indices),
            }
        ),
        stats,
    )


def build_token_target_batches(
    lengths: Sequence[int],
    partitions: Sequence[int],
    token_target: int = config.TOKEN_TARGET,
) -> list[list[int]]:
    if token_target <= 0:
        raise ValueError("token_target must be positive.")

    partitioned_examples: dict[int, list[tuple[int, int]]] = {}
    for index, (length, partition) in enumerate(zip(lengths, partitions)):
        if partition < 0:
            continue
        partitioned_examples.setdefault(int(partition), []).append((index, int(length)))

    batches: list[list[int]] = []
    for partition in sorted(partitioned_examples):
        partition_examples = sorted(
            partitioned_examples[partition],
            key=lambda item: item[1],
            reverse=True,
        )
        cursor = 0
        while cursor < len(partition_examples):
            longest_length = max(1, partition_examples[cursor][1])
            batch_size = max(1, max(0, token_target - 1) // longest_length)
            selected_examples = partition_examples[cursor : cursor + batch_size]
            batches.append([index for index, _ in selected_examples])
            cursor += len(selected_examples)

    return batches


def build_coverage_batches(
    lengths: Sequence[int],
    partitions: Sequence[int],
    pool_size: int = config.COVERAGE_POOL_SIZE,
    coverage_rounds: int = config.COVERAGE_ROUNDS,
    token_target: int = config.TOKEN_TARGET,
    seed: int = config.SEED,
) -> list[list[int]]:
    """
    Build a fixed-budget, no-replacement batch schedule across multiple coverage rounds.

    Preconditions:
        `lengths` and `partitions` must align 1:1 and contain at least one eligible sample.
        `pool_size`, `coverage_rounds`, and `token_target` must be positive.

    Failure modes:
        Raises ValueError for invalid arguments or when no eligible samples remain.
    """
    if len(lengths) != len(partitions):
        raise ValueError("lengths and partitions must have the same size.")
    if pool_size <= 0:
        raise ValueError("pool_size must be positive.")
    if coverage_rounds <= 0:
        raise ValueError("coverage_rounds must be positive.")
    if token_target <= 0:
        raise ValueError("token_target must be positive.")

    remaining_by_partition: dict[int, list[int]] = {}
    for index, partition in enumerate(partitions):
        if partition < 0:
            continue
        remaining_by_partition.setdefault(int(partition), []).append(index)
    if not remaining_by_partition:
        raise ValueError("Coverage scheduling requires at least one eligible sample.")

    rng = np.random.default_rng(seed)
    for indices in remaining_by_partition.values():
        rng.shuffle(indices)

    batches: list[list[int]] = []

    for _ in range(coverage_rounds):
        remaining_indices = [
            index
            for indices in remaining_by_partition.values()
            for index in indices
        ]
        if not remaining_indices:
            return batches

        round_budget = min(len(remaining_indices), pool_size)
        chosen_pool_offsets = rng.choice(
            len(remaining_indices),
            size=round_budget,
            replace=False,
        ).tolist()
        active_pool_by_partition: dict[int, list[int]] = {}
        for offset in chosen_pool_offsets:
            index = remaining_indices[offset]
            active_pool_by_partition.setdefault(int(partitions[index]), []).append(index)

        remaining_round_budget = round_budget
        while remaining_round_budget > 0:
            active_partitions = [
                partition
                for partition, indices in active_pool_by_partition.items()
                if indices
            ]
            if not active_partitions:
                break

            counts = np.asarray(
                [len(active_pool_by_partition[partition]) for partition in active_partitions],
                dtype=float,
            )
            if len(counts) == 1 or np.allclose(counts, counts[0]):
                weights = np.ones_like(counts, dtype=float)
            else:
                transformed_counts = np.asarray(scipy_stats.boxcox(counts)[0], dtype=float)
                transformed_counts = np.clip(transformed_counts, 1e-6, None)
                weights = transformed_counts / transformed_counts.sum()
                weights[-1] = max(0, 1.0 - weights[:-1].sum())  # Ensure exact sum=1
            weights = weights / weights.sum()  # Final robust normalization
            chosen_partition = int(rng.choice(active_partitions, p=weights))
            partition_indices = active_pool_by_partition[chosen_partition]
            longest_length = max(int(lengths[index]) for index in partition_indices)
            batch_size = max(1, max(0, token_target - 1) // max(1, longest_length))
            batch_size = min(batch_size, remaining_round_budget, len(partition_indices))

            chosen_offsets = sorted(
                rng.choice(len(partition_indices), size=batch_size, replace=False).tolist(),
                reverse=True,
            )
            batch = [partition_indices.pop(offset) for offset in chosen_offsets]
            batch.sort(key=lambda index: int(lengths[index]), reverse=True)
            global_partition_indices = remaining_by_partition[chosen_partition]
            for index in batch:
                global_partition_indices.remove(index)
            batches.append(batch)
            remaining_round_budget -= len(batch)

    return batches



def build_fixed_holdout_eval(
    lengths: Sequence[int],
    partitions: Sequence[int],
    holdout_size: int = config.EVAL_POOL_SIZE,
    token_target: int = config.TOKEN_TARGET,
    seed: int = config.SEED,
) -> tuple[list[int], list[list[int]]]:
    """
    Build a fixed eval holdout pool and return batches from it.
    
    Returns a tuple of (holdout_indices, batches) where:
      - holdout_indices: the fixed set of indices in the holdout eval pool
      - batches: list of no-replacement partition-weighted batches covering the holdout
    
    Preconditions:
        `lengths` and `partitions` must align 1:1 and contain at least one eligible sample.
        `holdout_size` must be positive and <= total eligible samples.
    
    Failure modes:
        Raises ValueError for invalid arguments or when too few eligible samples exist.
    """
    if len(lengths) != len(partitions):
        raise ValueError("lengths and partitions must have the same size.")
    if holdout_size <= 0:
        raise ValueError("holdout_size must be positive.")
    if token_target <= 0:
        raise ValueError("token_target must be positive.")

    # Collect eligible examples by partition
    by_partition: dict[int, list[tuple[int, int]]] = {}
    for index, partition in enumerate(partitions):
        if partition < 0:
            continue
        by_partition.setdefault(int(partition), []).append((index, int(lengths[index])))

    if not by_partition:
        raise ValueError("build_fixed_holdout_eval requires at least one eligible sample.")

    # Stratified random sampling: draw holdout_size examples proportionally from each partition
    rng = np.random.default_rng(seed)
    holdout_indices = []
    total_eligible = sum(len(indices) for indices in by_partition.values())
    holdout_size = min(holdout_size, total_eligible)

    for partition, indices in sorted(by_partition.items()):
        partition_count = len(indices)
        partition_target = max(1, round(holdout_size * partition_count / total_eligible))
        partition_target = min(partition_target, partition_count)
        sampled_offsets = rng.choice(
            partition_count, size=partition_target, replace=False
        ).tolist()
        for offset in sampled_offsets:
            holdout_indices.append(indices[offset][0])

    holdout_indices.sort()

    # Now build no-replacement batches from the holdout pool using the same scheduler as training
    remaining_by_partition: dict[int, list[int]] = {}
    for index in holdout_indices:
        partition = int(partitions[index])
        remaining_by_partition.setdefault(partition, []).append(index)

    for indices in remaining_by_partition.values():
        rng.shuffle(indices)

    batches: list[list[int]] = []
    remaining_round_budget = len(holdout_indices)

    while remaining_round_budget > 0:
        active_partitions = [
            partition
            for partition, indices in remaining_by_partition.items()
            if indices
        ]
        if not active_partitions:
            break

        # Compute Box-Cox weights over active partitions
        counts = np.asarray(
            [len(remaining_by_partition[partition]) for partition in active_partitions],
            dtype=float,
        )
        if len(counts) == 1 or np.allclose(counts, counts[0]):
            weights = np.ones_like(counts, dtype=float)
        else:
            transformed_counts = np.asarray(scipy_stats.boxcox(counts)[0], dtype=float)
            transformed_counts = np.clip(transformed_counts, 1e-6, None)
            weights = transformed_counts / transformed_counts.sum()
            weights[-1] = max(0, 1.0 - weights[:-1].sum())  # Ensure exact sum=1
        weights = weights / weights.sum()  # Final robust normalization

        chosen_partition = int(rng.choice(active_partitions, p=weights))
        partition_indices = remaining_by_partition[chosen_partition]

        longest_length = max(int(lengths[index]) for index in partition_indices)
        batch_size = max(1, max(0, token_target - 1) // max(1, longest_length))
        batch_size = min(batch_size, remaining_round_budget, len(partition_indices))

        chosen_offsets = sorted(
            rng.choice(len(partition_indices), size=batch_size, replace=False).tolist(),
            reverse=True,
        )
        batch = [partition_indices.pop(offset) for offset in chosen_offsets]
        batch.sort(key=lambda index: int(lengths[index]), reverse=True)
        batches.append(batch)
        remaining_round_budget -= len(batch)

    return holdout_indices, batches

def estimate_training_steps(
    dataset: Dataset,
    gradient_accumulation_steps: int = config.GRADIENT_ACCUMULATION_STEPS,
    token_target: int = config.TOKEN_TARGET,
    pool_size: int = config.COVERAGE_POOL_SIZE,
    coverage_rounds: int = config.COVERAGE_ROUNDS,
    seed: int = config.SEED,
) -> int:
    if len(dataset) == 0:
        raise ValueError("Cannot estimate training steps for an empty dataset.")
    micro_batches = build_coverage_batches(
        dataset["length"],
        dataset["length_partition"],
        pool_size=pool_size,
        coverage_rounds=coverage_rounds,
        token_target=token_target,
        seed=seed,
    )
    optimizer_steps_per_epoch = max(
        1,
        math.ceil(len(micro_batches) / max(1, gradient_accumulation_steps)),
    )
    return max(10, optimizer_steps_per_epoch)
