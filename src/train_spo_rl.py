#!/usr/bin/env python3
"""
SPO/RL training: Policy optimization with reward model for format enforcement.
Starts fresh from base model (no corrupted LoRA adapter).
Uses weighted loss: loss = ce_loss * (1 - reward).
"""
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import Tuple

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig, TaskType
from torch.optim import AdamW
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_contrastive_data(path: str) -> list:
    """Load training data with contrastive NOT_ENTAILED context."""
    logger.info(f"Loading contrastive data from {path}")
    with open(path) as f:
        data = [json.loads(line) for line in f]
    
    processed = []
    for item in data:
        text = f"<|user|>\n{item['input_text']}<|end|>\n<|assistant|>\n{item['output_text']}<|end|>"
        processed.append({"text": text, "output": item['output_text']})
    
    logger.info(f"Loaded {len(processed)} training samples with contrastive context")
    return processed

def compute_reward(text: str) -> float:
    """Score triplet structure correctness."""
    if not text or not isinstance(text, str):
        return 0.0
    
    score = 0.5
    required = ["[ENTAILED]", "[/ENTAILED]", "[NOT_ENTAILED]", "[/NOT_ENTAILED]"]
    
    for marker in required:
        if marker in text:
            score += 0.1
        else:
            score -= 0.1
    
    if "confidence:" in text:
        score += 0.15
    
    # Penalize JSON/garbage output
    if "{" in text or "}" in text or "[{" in text:
        score -= 0.3
    
    # Bonus for complete structure
    if all(m in text for m in required):
        score += 0.2
    
    return max(0.0, min(1.0, score))

def train_spo_rl(
    dataset_path: str = "/tmp/gen-qwen3-qlora/output/train_contrastive.jsonl",
    output_dir: str = "/tmp/gen-qwen3-qlora/output/spo_adapter",
    num_epochs: int = 3,
    learning_rate: float = 5e-5,
):
    """Train with SPO/RL using fresh base model."""
    logger.info("=" * 80)
    logger.info("SPO/RL TRAINING: Fresh Base Model + Reward Signal")
    logger.info("=" * 80)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Load fresh base model
    logger.info("Loading fresh base model: Qwen/Qwen3-0.6B")
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-0.6B",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        load_in_4bit=True,
    )
    
    # Apply LoRA
    logger.info("Applying LoRA configuration")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_config)
    model.train()
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    
    # Load data
    data = load_contrastive_data(dataset_path)
    
    # Setup optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    # Training loop
    logger.info(f"Starting training for {num_epochs} epochs ({len(data)} samples/epoch)")
    logger.info("-" * 80)
    
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_rewards = []
        
        for batch_idx, sample in enumerate(data):
            # Tokenize
            inputs = tokenizer(
                sample["text"],
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            
            # Forward pass: CE loss
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            ce_loss = output.loss
            
            # Compute reward for this sample's output
            reward = compute_reward(sample["output"])
            
            # Weighted loss: ce_loss * (1 - reward)
            # If reward=0.9 (good), weight=0.1 → less training signal
            # If reward=0.1 (bad), weight=0.9 → more training signal
            weight = 1.0 - reward
            weighted_loss = ce_loss * weight
            
            # Backward pass
            optimizer.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += weighted_loss.item()
            epoch_rewards.append(reward)
            
            if (batch_idx + 1) % 10 == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                avg_reward = np.mean(epoch_rewards[-10:])
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | Batch {batch_idx+1}/{len(data)} | "
                    f"Loss: {avg_loss:.4f} | Avg Reward: {avg_reward:.3f}"
                )
        
        # End of epoch
        epoch_loss /= len(data)
        avg_reward = np.mean(epoch_rewards)
        logger.info(
            f"\n>>> Epoch {epoch+1}/{num_epochs} Complete\n"
            f"    Avg Loss: {epoch_loss:.4f} | Avg Reward: {avg_reward:.3f}\n"
        )
    
    # Save trained model
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving trained model to {output_dir}")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    
    logger.info("=" * 80)
    logger.info("SPO/RL training complete!")
    logger.info("=" * 80)
    
    return model, tokenizer

if __name__ == "__main__":
    train_spo_rl(
        dataset_path="/tmp/gen-qwen3-qlora/output/train_contrastive.jsonl",
        output_dir="/tmp/gen-qwen3-qlora/output/spo_adapter",
        num_epochs=3,
        learning_rate=5e-5,
    )
