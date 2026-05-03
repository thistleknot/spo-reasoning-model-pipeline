from functools import partial
import inspect
from typing import Any

import datasets
import torch
from torch.utils.data import DataLoader, Sampler
from transformers.trainer_utils import seed_worker

import src.config as config
from src.data import build_coverage_batches, build_token_target_batches

SFTConfig = None
SFTTrainer = None
LengthAwareSFTTrainer = None


def _ensure_trl_imported() -> None:
    global SFTConfig, SFTTrainer, LengthAwareSFTTrainer
    if SFTConfig is None:
        from trl import SFTConfig as _SFTConfig

        SFTConfig = _SFTConfig
    if SFTTrainer is None:
        from trl import SFTTrainer as _SFTTrainer

        SFTTrainer = _SFTTrainer
    if LengthAwareSFTTrainer is None and hasattr(SFTTrainer, "get_train_dataloader"):
        class _TokenTargetBatchSampler(Sampler[list[int]]):
            def __init__(
                self,
                dataset: Any,
                token_target: int,
                pool_size: int | None = None,
                coverage_rounds: int = 1,
                seed: int = config.SEED,
            ) -> None:
                if pool_size is None:
                    self._batches = build_token_target_batches(
                        dataset["length"],
                        dataset["length_partition"],
                        token_target=token_target,
                    )
                    return

                self._batches = build_coverage_batches(
                    dataset["length"],
                    dataset["length_partition"],
                    pool_size=pool_size,
                    coverage_rounds=coverage_rounds,
                    token_target=token_target,
                    seed=seed,
                )

            def __iter__(self):
                return iter(self._batches)

            def __len__(self) -> int:
                return len(self._batches)

        class _LengthAwareSFTTrainer(SFTTrainer):
            def __init__(self, *args, token_target: int, **kwargs) -> None:
                self._token_target = token_target
                super().__init__(*args, **kwargs)

            def _build_length_aware_dataloader(
                self,
                dataset: Any,
                description: str,
                is_training: bool,
                dataloader_key: str | None = None,
            ) -> DataLoader:
                if dataset is None:
                    raise ValueError(f"{description} dataset is required.")

                data_collator = self.data_collator
                dataloader_dataset = dataset
                if isinstance(dataset, datasets.Dataset):
                    dataloader_dataset = self._remove_unused_columns(dataset, description=description)
                else:
                    data_collator = self._get_collator_with_removed_columns(
                        self.data_collator,
                        description=description,
                    )

                dataloader_params = {
                    "batch_sampler": _TokenTargetBatchSampler(
                        dataset,
                        token_target=self._token_target,
                        pool_size=config.COVERAGE_POOL_SIZE,
                        coverage_rounds=config.COVERAGE_ROUNDS if is_training else 1,
                        seed=config.SEED,
                    ),
                    "collate_fn": data_collator,
                    "num_workers": self.args.dataloader_num_workers,
                    "pin_memory": self.args.dataloader_pin_memory,
                    "persistent_workers": self.args.dataloader_persistent_workers,
                    "multiprocessing_context": "fork"
                    if torch.backends.mps.is_available() and self.args.dataloader_num_workers > 1
                    else None,
                }
                if self.args.dataloader_num_workers > 0:
                    dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor
                    if is_training:
                        dataloader_params["worker_init_fn"] = partial(
                            seed_worker,
                            num_workers=self.args.dataloader_num_workers,
                            rank=self.args.process_index,
                        )

                dataloader = self.accelerator.prepare(
                    DataLoader(dataloader_dataset, **dataloader_params)
                )
                if dataloader_key is not None and self.args.dataloader_persistent_workers:
                    if hasattr(self, "_eval_dataloaders"):
                        self._eval_dataloaders[dataloader_key] = dataloader
                    else:
                        self._eval_dataloaders = {dataloader_key: dataloader}

                return dataloader

            def get_train_dataloader(self) -> DataLoader:
                if self.train_dataset is None:
                    raise ValueError("Trainer: training requires a train_dataset.")
                return self._build_length_aware_dataloader(
                    self.train_dataset,
                    description="Training",
                    is_training=True,
                )

            def get_eval_dataloader(self, eval_dataset: str | Any | None = None) -> DataLoader:
                if eval_dataset is None and self.eval_dataset is None:
                    raise ValueError("Trainer: evaluation requires an eval_dataset.")
                dataloader_key = eval_dataset if isinstance(eval_dataset, str) else "eval"
                if (
                    hasattr(self, "_eval_dataloaders")
                    and dataloader_key in self._eval_dataloaders
                    and self.args.dataloader_persistent_workers
                ):
                    return self._eval_dataloaders[dataloader_key]

                resolved_eval_dataset = (
                    self.eval_dataset[eval_dataset]
                    if isinstance(eval_dataset, str)
                    else eval_dataset
                    if eval_dataset is not None
                    else self.eval_dataset
                )
                return self._build_length_aware_dataloader(
                    resolved_eval_dataset,
                    description="Evaluation",
                    is_training=False,
                    dataloader_key=dataloader_key,
                )

        LengthAwareSFTTrainer = _LengthAwareSFTTrainer


def build_training_args(
    output_dir: str,
    lr: float,
    lr_scheduler_type: str,
    warmup_ratio: float,
    max_steps: int | None,
    num_train_epochs: float | None = None,
    per_device_batch_size: int = 4,
    gradient_accumulation_steps: int = 4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    max_seq_length: int = 512,
) -> Any:
    _ensure_trl_imported()
    kwargs = {
        "output_dir": output_dir,
        "learning_rate": lr,
        "lr_scheduler_type": lr_scheduler_type,
        "warmup_ratio": warmup_ratio,
        "per_device_train_batch_size": per_device_batch_size,
        "per_device_eval_batch_size": per_device_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "weight_decay": weight_decay,
        "max_grad_norm": max_grad_norm,
        "gradient_checkpointing": True,
        "logging_steps": 10,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "remove_unused_columns": True,
        "dataset_text_field": "text",
        "max_length": max_seq_length,
        "save_strategy": "no",
    }

    if max_steps is not None:
        kwargs["max_steps"] = max_steps
        kwargs["num_train_epochs"] = 1.0
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = max(1, max_steps // max(1, config.COVERAGE_ROUNDS))
    else:
        kwargs["max_steps"] = -1
        kwargs["num_train_epochs"] = 3.0 if num_train_epochs is None else num_train_epochs
        kwargs["eval_strategy"] = "epoch"

    return SFTConfig(**kwargs)


def run_trial(
    model: Any,
    tokenizer: Any,
    train_ds: Any,
    eval_ds: Any,
    training_args: Any,
    max_seq_length: int = 512,
) -> float:
    _ensure_trl_imported()
    trainer_class = SFTTrainer
    if (
        LengthAwareSFTTrainer is not None
        and hasattr(train_ds, "column_names")
        and "input_ids" in train_ds.column_names
        and "length" in train_ds.column_names
        and "length_partition" in train_ds.column_names
    ):
        trainer_class = LengthAwareSFTTrainer

    trainer_signature = inspect.signature(trainer_class.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "args": training_args,
    }
    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_signature:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_signature:
        trainer_kwargs["max_seq_length"] = max_seq_length
    if "token_target" in trainer_signature:
        trainer_kwargs["token_target"] = config.TOKEN_TARGET

    trainer = trainer_class(**trainer_kwargs)
    trainer.train()
    metrics = trainer.evaluate()
    return float(metrics["eval_loss"])
