#!/usr/bin/env python3
"""
Policy gradient training with reward model for semantic triplet format enforcement.
Uses weighted loss: loss = ce_loss * (1 - reward) to push model toward high-reward outputs.
"""
import json
import torch
import numpy as np
from pathlib import Path
from typing import Tuple
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, get_peft_model, LoraConfig, TaskType
from torch.utils.data import DataLoader
from torch.optim import AdamW
import logging

import sys
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from config import (
    MODEL_ID, DATASET_PATH, BEST_ADAPTER_DIR, OUTPUT_DIR,
    MAX_SEQ_LENGTH, PER_DEVICE_BATCH_SIZE, SEED
)
from reward_model import compute_reward

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_best_adapter():
    """Load base model and attach best LoRA adapter."""
    logger.info(f"Loading base model: {MODEL_ID}")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        load_in_4bit=True,
    )
    
    logger.info(f"Loading best adapter from {BEST_ADAPTER_DIR}")
    model = PeftModel.from_pretrained(base_model, BEST_ADAPTER_DIR, is_trainable=True)
    tokenizer = AutoTokenizer.from_pretrained(BEST_ADAPTER_DIR)
    
    return model, tokenizer

def prepare_training_data(tokenizer, dataset_path: str = DATASET_PATH) -> Tuple[torch.utils.data.Dataset, list]:
    """Load and tokenize training data."""
    logger.info(f"Loading dataset from {dataset_path}")
    
    with open(dataset_path) as f:
        data = [json.loads(line) for line in f]
    
    processed = []
    for item in data:
        # Format: <|user|>\n{input}<|end|>\n<|assistant|>\n{output}<|end|>
        text = f"<|user|>\n{item['input_text']}<|end|>\n<|assistant|>\n{item['output_text']}<|end|>"
        processed.append({"text": text, "output": item['output_text']})
    
    logger.info(f"Loaded {len(processed)} training samples")
    return processed

def compute_weighted_loss(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    output_text: str,
    device: str = "cuda"
) -> Tuple[torch.Tensor, float]:
    """
    Compute weighted loss where weight = (1 - reward).
    High-reward outputs get low weight (less training signal).
    Low-reward outputs get high weight (more training signal).
    """
    # Forward pass
    output = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    ce_loss = output.loss
    
    # Compute reward for this output
    reward = compute_reward(output_text)
    
    # Weighted loss: ce_loss * (1 - reward)
    # If reward=0.9 (good), weight=0.1 (low signal)
    # If reward=0.1 (bad), weight=0.9 (high signal)
    weight = 1.0 - reward
    weighted_loss = ce_loss * weight
    
    return weighted_loss, reward

def train_policy_gradient(
    num_epochs: int = 5,
    learning_rate: float = 1e-4,
    device: str = "cuda"
):
    """Train model with policy gradient using reward signal."""
    logger.info("Starting policy gradient training...")
    
    # Load model and tokenizer
    model, tokenizer = load_best_adapter()
    model.train()
    model.to(device)
    
    # Load training data
    processed_data = prepare_training_data(tokenizer)
    
    # Setup optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    # Training loop
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        epoch_rewards = []
        
        for batch_idx, sample in enumerate(processed_data):
            # Tokenize
            inputs = tokenizer(
                sample["text"],
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                return_tensors="pt"
            )
            
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            
            # Compute weighted loss
            weighted_loss, reward = compute_weighted_loss(
                model,
                tokenizer,
                input_ids,
                attention_mask,
                sample["output"],
                device=device
            )
            
            # Backward pass
            optimizer.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += weighted_loss.item()
            epoch_rewards.append(reward)
            
            if (batch_idx + 1) % 5 == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                avg_reward = np.mean(epoch_rewards[-5:])
                logger.info(
                    f"Epoch {epoch+1}/{num_epochs} | Batch {batch_idx+1}/{len(processed_data)} | "
                    f"Loss: {avg_loss:.4f} | Avg Reward: {avg_reward:.4f}"
                )
        
        # End of epoch
        epoch_loss /= len(processed_data)
        avg_reward = np.mean(epoch_rewards)
        logger.info(
            f"\n=== Epoch {epoch+1}/{num_epochs} Complete ===\n"
            f"  Avg Loss: {epoch_loss:.4f}\n"
            f"  Avg Reward: {avg_reward:.4f}\n"
        )
    
    # Save trained model
    output_dir = Path(OUTPUT_DIR) / "pg_adapter"
    logger.info(f"Saving trained adapter to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    logger.info("Policy gradient training complete!")
    return model, tokenizer

if __name__ == "__main__":
    train_policy_gradient(num_epochs=5, learning_rate=1e-4)
