from typing import Any

import torch

import src.config as config

AutoModelForCausalLM = None
AutoTokenizer = None
BitsAndBytesConfig = None
LoraConfig = None
TaskType = None
get_peft_model = None


def _ensure_transformers_imported() -> None:
    global AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if AutoModelForCausalLM is None:
        from transformers import AutoModelForCausalLM as _AutoModelForCausalLM

        AutoModelForCausalLM = _AutoModelForCausalLM
    if AutoTokenizer is None:
        from transformers import AutoTokenizer as _AutoTokenizer

        AutoTokenizer = _AutoTokenizer
    if BitsAndBytesConfig is None:
        from transformers import BitsAndBytesConfig as _BitsAndBytesConfig

        BitsAndBytesConfig = _BitsAndBytesConfig


def _ensure_peft_imported() -> None:
    global LoraConfig, TaskType, get_peft_model
    if LoraConfig is None:
        from peft import LoraConfig as _LoraConfig

        LoraConfig = _LoraConfig
    if TaskType is None:
        from peft import TaskType as _TaskType

        TaskType = _TaskType
    if get_peft_model is None:
        from peft import get_peft_model as _get_peft_model

        get_peft_model = _get_peft_model


def build_bnb_config() -> Any:
    _ensure_transformers_imported()
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(model_id: str | None = None) -> Any:
    _ensure_transformers_imported()
    return AutoModelForCausalLM.from_pretrained(
        model_id or config.MODEL_ID,
        quantization_config=build_bnb_config(),
        device_map="auto",
        torch_dtype=torch.float16,
    )


def load_tokenizer(model_id: str | None = None) -> Any:
    _ensure_transformers_imported()
    tokenizer = AutoTokenizer.from_pretrained(model_id or config.MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def apply_lora(
    model: Any,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: list[str] | str,
) -> Any:
    _ensure_peft_imported()
    resolved_target_modules = config.TARGET_MODULES_MAP.get(target_modules, target_modules)
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=resolved_target_modules,
        task_type=TaskType.CAUSAL_LM,
    )
    return get_peft_model(model, lora_config)
