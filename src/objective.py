import os

import torch

import src.config as config
from src.data import build_length_filtered_dataset, estimate_training_steps
from src.model import apply_lora, load_base_model, load_tokenizer
from src.trainer import build_training_args, run_trial


def optuna_objective(trial, model_id, tokenizer, train_ds, eval_ds) -> float:
    del tokenizer
    lora_r = trial.suggest_categorical("lora_r", [8, 16, 32, 64])
    lora_alpha = trial.suggest_categorical("lora_alpha", [16, 32, 64])
    target_modules = trial.suggest_categorical("target_modules", ["qkv", "qkvo", "all_linear"])
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    lr_scheduler_type = trial.suggest_categorical(
        "lr_scheduler_type",
        ["cosine", "linear", "constant_with_warmup"],
    )
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.15)
    lora_dropout = trial.suggest_float("lora_dropout", 0.0, 0.15)
    weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
    max_grad_norm = trial.suggest_float("max_grad_norm", 0.3, 3.0)

    model = None
    loaded_tokenizer = None
    try:
        loaded_tokenizer = load_tokenizer(model_id)
        train_dataset, filter_stats = build_length_filtered_dataset(
            train_ds,
            tokenizer=loaded_tokenizer,
            max_seq_length=config.MAX_SEQ_LENGTH,
        )
        eval_dataset, _ = build_length_filtered_dataset(
            eval_ds,
            tokenizer=loaded_tokenizer,
            max_seq_length=config.MAX_SEQ_LENGTH,
            filter_stats=filter_stats,
        )
        training_steps = estimate_training_steps(
            train_dataset,
            gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
            token_target=config.TOKEN_TARGET,
            pool_size=config.COVERAGE_POOL_SIZE,
            coverage_rounds=config.COVERAGE_ROUNDS,
            seed=config.SEED,
        )
        model = load_base_model(model_id)
        model = apply_lora(
            model=model,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        training_args = build_training_args(
            output_dir=os.path.join(config.OUTPUT_DIR, f"trial-{trial.number}"),
            lr=learning_rate,
            lr_scheduler_type=lr_scheduler_type,
            warmup_ratio=warmup_ratio,
            max_steps=training_steps,
            per_device_batch_size=config.PER_DEVICE_BATCH_SIZE,
            gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            max_seq_length=config.MAX_SEQ_LENGTH,
        )
        return run_trial(
            model=model,
            tokenizer=loaded_tokenizer,
            train_ds=train_dataset,
            eval_ds=eval_dataset,
            training_args=training_args,
            max_seq_length=config.MAX_SEQ_LENGTH,
        )
    finally:
        del model
        del loaded_tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
