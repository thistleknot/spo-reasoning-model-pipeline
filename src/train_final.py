import json
import os

import mlflow

import src.config as config
from src.data import build_length_filtered_dataset, estimate_training_steps, load_dataset, split_dataset
from src.model import apply_lora, load_base_model, load_tokenizer
from src.trainer import build_training_args, run_trial
from src.search import _current_best_params_metadata


def load_best_params(path: str | None = None) -> dict:
    target_path = path or config.BEST_PARAMS_PATH
    if not os.path.exists(target_path):
        raise FileNotFoundError(
            f"Best parameters file not found at {target_path}. Run python src/main.py first."
        )
    if not os.path.exists(config.BEST_PARAMS_METADATA_PATH):
        raise FileNotFoundError(
            "Best-parameter metadata is missing. Re-run the Optuna search for the current sampling policy."
        )
    with open(config.BEST_PARAMS_METADATA_PATH, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if metadata != _current_best_params_metadata():
        raise ValueError(
            "Best parameters were produced under a different sampling policy. Re-run the Optuna search."
        )
    with open(target_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def run_final_training(best_params_path: str | None = None, skip_filter: bool = False) -> float:
    best_params = load_best_params(best_params_path)
    os.makedirs(config.BEST_ADAPTER_DIR, exist_ok=True)

    dataset = load_dataset(config.DATASET_PATH)
    train_dataset, eval_dataset = split_dataset(
        dataset,
        eval_fraction=config.EVAL_FRACTION,
        seed=config.SEED,
    )
    tokenizer = load_tokenizer(config.MODEL_ID)
    train_dataset, filter_stats = build_length_filtered_dataset(
        train_dataset,
        tokenizer=tokenizer,
        max_seq_length=config.MAX_SEQ_LENGTH,
        skip_filter=skip_filter,
    )
    eval_dataset, _ = build_length_filtered_dataset(
        eval_dataset,
        tokenizer=tokenizer,
        max_seq_length=config.MAX_SEQ_LENGTH,
        filter_stats=filter_stats,
        skip_filter=skip_filter,
    )
    training_steps = estimate_training_steps(
        train_dataset,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        token_target=config.TOKEN_TARGET,
        pool_size=config.COVERAGE_POOL_SIZE,
        coverage_rounds=config.COVERAGE_ROUNDS,
        seed=config.SEED,
    )
    model = load_base_model(config.MODEL_ID)
    model = apply_lora(
        model=model,
        lora_r=best_params["lora_r"],
        lora_alpha=best_params["lora_alpha"],
        lora_dropout=best_params["lora_dropout"],
        target_modules=best_params["target_modules"],
    )

    training_args = build_training_args(
        output_dir=config.OUTPUT_DIR,
        lr=best_params["learning_rate"],
        lr_scheduler_type=best_params["lr_scheduler_type"],
        warmup_ratio=best_params["warmup_ratio"],
        max_steps=training_steps,
        per_device_batch_size=config.PER_DEVICE_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        weight_decay=best_params["weight_decay"],
        max_grad_norm=best_params["max_grad_norm"],
        max_seq_length=config.MAX_SEQ_LENGTH,
    )

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("qwen3-qlora")
    with mlflow.start_run(run_name="final-training"):
        for key, value in best_params.items():
            mlflow.log_param(key, value)
        mlflow.log_param("sampling_policy_tag", config.SAMPLING_POLICY_TAG)
        eval_loss = run_trial(
            model=model,
            tokenizer=tokenizer,
            train_ds=train_dataset,
            eval_ds=eval_dataset,
            training_args=training_args,
            max_seq_length=config.MAX_SEQ_LENGTH,
        )
        mlflow.log_metric("eval_loss", eval_loss)

    model.save_pretrained(config.BEST_ADAPTER_DIR)
    tokenizer.save_pretrained(config.BEST_ADAPTER_DIR)
    return eval_loss
