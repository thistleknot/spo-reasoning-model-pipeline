#!/usr/bin/env python3
"""
Inference with constrained decoding to enforce triplet format.
Uses token masking to ensure output conforms to [THROUGHLINE]/[ENTAILED]/[NOT_ENTAILED] structure.
"""
import sys
import json
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.resolve()))

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from config import MODEL_ID, BEST_ADAPTER_DIR
from reward_model import compute_reward

class ConstrainedTripletDecoder:
    """Generates semantic triplets with structural constraints."""
    
    def __init__(self, model_id=MODEL_ID, adapter_dir=BEST_ADAPTER_DIR):
        print(f"Loading base model: {model_id}")
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            load_in_4bit=True,
        )
        print(f"Loading adapter: {adapter_dir}")
        self.model = PeftModel.from_pretrained(self.base_model, adapter_dir, is_trainable=False)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        self.device = self.model.device
    
    def _get_allowed_tokens(self, current_output: str) -> set:
        """
        State machine: dynamically determine allowed tokens based on current output.
        Enforces structure: [THROUGHLINE]...confidence:...[/THROUGHLINE]
                          [ENTAILED]...[/ENTAILED]
                          [NOT_ENTAILED]...[/NOT_ENTAILED]
        """
        if not current_output.strip():
            return self._tokens_for_string("[THROUGHLINE]\n")
        
        if "[THROUGHLINE]" not in current_output:
            return self._tokens_for_string("[THROUGHLINE]\n")
        
        if "[/THROUGHLINE]" not in current_output:
            # Inside throughline, must have confidence before closing
            if "confidence:" not in current_output:
                return self._tokens_for_string("confidence: ")
            else:
                return self._tokens_for_string("[/THROUGHLINE]\n")
        
        if "[ENTAILED]" not in current_output:
            return self._tokens_for_string("\n[ENTAILED]\n")
        
        if "[/ENTAILED]" not in current_output:
            # In entailed section, allow triplet components or closing
            return set().union(
                self._tokens_for_string("|"),
                self._tokens_for_string("(observed)"),
                self._tokens_for_string("(inferred)"),
                self._tokens_for_string("confidence:"),
                self._tokens_for_string("\n"),
                self._tokens_for_string("[/ENTAILED]"),
            )
        
        if "[NOT_ENTAILED]" not in current_output:
            return self._tokens_for_string("\n[NOT_ENTAILED]\n")
        
        if "[/NOT_ENTAILED]" not in current_output:
            # In not_entailed section, allow triplet components or closing
            return set().union(
                self._tokens_for_string("|"),
                self._tokens_for_string("(observed)"),
                self._tokens_for_string("(inferred)"),
                self._tokens_for_string("confidence:"),
                self._tokens_for_string("\n"),
                self._tokens_for_string("[/NOT_ENTAILED]"),
            )
        
        # All sections complete, can generate anything
        return set(range(self.tokenizer.vocab_size))
    
    def _tokens_for_string(self, s: str) -> set:
        """Get token IDs for a string."""
        tokens = self.tokenizer(s, add_special_tokens=False)["input_ids"]
        return set(tokens) if tokens else {self.tokenizer.eos_token_id}
    
    def generate(self, quote: str, max_length: int = 512) -> str:
        """Generate semantic triplets with structural constraints."""
        prompt = f"Quote: {quote}\n\nGenerate semantic triplets:\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        generated_tokens = list(inputs["input_ids"][0])
        
        for step in range(max_length - len(generated_tokens)):
            # Get logits for next token
            with torch.no_grad():
                output = self.model(input_ids=torch.tensor([generated_tokens]).to(self.device))
                logits = output.logits[0, -1, :]
            
            # Get allowed tokens
            current_output = self.tokenizer.decode(generated_tokens)
            allowed = self._get_allowed_tokens(current_output)
            
            # Mask disallowed tokens to -inf
            mask = torch.ones_like(logits) * -float('inf')
            for token_id in allowed:
                if token_id < len(mask):
                    mask[token_id] = 0
            logits_masked = logits + mask
            
            # Sample next token
            probs = torch.softmax(logits_masked, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            
            # Check for end-of-sequence
            if next_token == self.tokenizer.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            
            # Stop if structure is complete
            full_output = self.tokenizer.decode(generated_tokens)
            if all(x in full_output for x in ["[THROUGHLINE]", "[/THROUGHLINE]", "[ENTAILED]", 
                                               "[/ENTAILED]", "[NOT_ENTAILED]", "[/NOT_ENTAILED]"]):
                break
        
        full_output = self.tokenizer.decode(generated_tokens)
        
        # Extract just the structured output
        if "[THROUGHLINE]" in full_output:
            start = full_output.index("[THROUGHLINE]")
            full_output = full_output[start:]
        
        return full_output.strip()

def validate_triplets(text: str) -> dict:
    """Validate that output has all required sections."""
    errors = []
    required = ["[THROUGHLINE]", "[/THROUGHLINE]", "[ENTAILED]", "[/ENTAILED]", 
                "[NOT_ENTAILED]", "[/NOT_ENTAILED]"]
    for marker in required:
        if marker not in text:
            errors.append(f"Missing {marker}")
    
    if "confidence:" not in text:
        errors.append("Missing confidence scores")
    
    return {"valid": len(errors) == 0, "errors": errors}

def main():
    print("=" * 80)
    print("CONSTRAINED SEMANTIC TRIPLET INFERENCE")
    print("=" * 80)
    
    decoder = ConstrainedTripletDecoder()
    
    # Test quotes (not in training set)
    test_quotes = [
        "By the pricking of my thumbs, Something wicked this way comes.",
        "First they ignore you. Then they ridicule you. And then they attack you.",
        "Curiouser and curiouser!",
    ]
    
    results = []
    for i, quote in enumerate(test_quotes, 1):
        print(f"\n[Test {i}] {quote[:60]}...")
        print("-" * 80)
        
        output = decoder.generate(quote)
        validity = validate_triplets(output)
        reward = compute_reward(output)
        
        print(f"Valid format: {'✅' if validity['valid'] else '❌'}")
        print(f"Reward score: {reward:.3f}")
        if validity['errors']:
            for error in validity['errors']:
                print(f"  • {error}")
        
        print(f"\n[Output]")
        lines = output.split('\n')
        for line in lines[:30]:
            print(f"  {line}")
        if len(lines) > 30:
            remaining = len(lines) - 30
            print(f"  ... [{remaining} more lines]")
        
        results.append(validity['valid'])
    
    print("\n" + "=" * 80)
    print(f"Summary: {sum(results)}/{len(results)} valid outputs")
    print("=" * 80)
    
    return 0 if all(results) else 1

if __name__ == "__main__":
    sys.exit(main())
