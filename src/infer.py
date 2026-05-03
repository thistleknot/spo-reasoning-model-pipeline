"""Inference on fine-tuned Qwen3-0.6B QLoRA model with schema validation.

Entry point: python src/infer.py

Loads merged model+adapter from BEST_ADAPTER_DIR, runs inference on input JSONL,
extracts+validates triplet-abduction JSON schema, writes results with validity metrics.
"""
import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

import src.config as config
from src.data import format_sample
from src.infer_schemas import extract_and_validate

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_merged_model_and_tokenizer():
    """Load base model, merge with adapter, return merged model and tokenizer.
    
    Preconditions:
        config.BEST_ADAPTER_DIR must exist and contain adapter files.
        config.MODEL_ID must be a valid HuggingFace model ID.
        
    Guarantees:
        Returns (model, tokenizer) ready for inference.
        Model is set to eval mode and merged (LoRA weights applied).
    """
    logger.info(f"Loading base model: {config.MODEL_ID}")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    
    logger.info(f"Loading adapter from: {config.BEST_ADAPTER_DIR}")
    model = PeftModel.from_pretrained(base_model, config.BEST_ADAPTER_DIR)
    model = model.merge_and_unload()
    model.eval()
    
    return model, tokenizer


def run_inference(model, tokenizer, input_path: str, output_path: str):
    """Run inference on input JSONL, validate schema, save results.
    
    If first attempt generates prose instead of JSON, try a corrective prompt.
    
    Args:
        model: Merged fine-tuned model ready for generation
        tokenizer: Tokenizer for encoding/decoding
        input_path: Path to JSONL with input_text records
        output_path: Path to write inference_results.json
        
    Returns:
        results: List of result dicts
    """
    results = []
    valid_count = 0
    
    logger.info(f"Reading inputs from: {input_path}")
    with open(input_path, "r") as f:
        for line_idx, line in enumerate(f, 1):
            if not line.strip():
                continue
            
            record = json.loads(line)
            quote = record["input_text"]
            
            # ===== FIRST ATTEMPT =====
            chat_input = f"<|user|>\n{quote}<|end|>\n<|assistant|>\n"
            
            inputs = tokenizer(chat_input, return_tensors="pt").to(model.device)
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_length=config.INFERENCE_MAX_LENGTH,
                    temperature=config.INFERENCE_TEMPERATURE,
                    top_p=config.INFERENCE_TOP_P,
                    eos_token_id=tokenizer.eos_token_id,
                )
            
            output_text = tokenizer.decode(output[0], skip_special_tokens=True)
            assistant_start = output_text.find("<|assistant|>\n")
            if assistant_start != -1:
                output_text = output_text[assistant_start + len("<|assistant|>\n"):].strip()
            
            # Extract and validate schema
            extracted, error_msg = extract_and_validate(output_text)
            first_attempt_raw = output_text
            
            # ===== RETRY WITH CORRECTION PROMPT IF FAILED =====
            if extracted is None:
                corrective_prompt = f"""<|user|>
Analyze this quote and respond with JSON triplet-abduction analysis:
"{quote}"

Respond ONLY with valid JSON in this format:
{{"entailed_triplets": [...], "non_entailed_triplets": [...], "conclusion": "..."}}
<|end|>
<|assistant|>
"""
                
                inputs2 = tokenizer(corrective_prompt, return_tensors="pt").to(model.device)
                with torch.no_grad():
                    output2 = model.generate(
                        **inputs2,
                        max_length=config.INFERENCE_MAX_LENGTH,
                        temperature=0.1,  # Even lower for correction attempt
                        top_p=0.95,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                
                output_text2 = tokenizer.decode(output2[0], skip_special_tokens=True)
                assistant_start2 = output_text2.find("<|assistant|>\n")
                if assistant_start2 != -1:
                    output_text2 = output_text2[assistant_start2 + len("<|assistant|>\n"):].strip()
                
                # Try correction output
                extracted, error_msg = extract_and_validate(output_text2)
                if extracted is not None:
                    output_text = output_text2  # Use corrected version
            
            if extracted is not None:
                valid_count += 1
                status = "✓"
                result = {
                    "quote": quote,
                    "extracted_json": extracted,
                    "valid": True,
                }
            else:
                status = "✗"
                result = {
                    "quote": quote,
                    "extracted_json": None,
                    "error": error_msg,
                    "raw_output": first_attempt_raw[:500],  # Debug fallback
                    "valid": False,
                }
            
            results.append(result)
            
            # Log progress
            conclusion_preview = extracted["conclusion"][:70] if extracted else error_msg[:70]
            logger.info(f"{status} [{line_idx}] {quote[:60]} → {conclusion_preview}")
    
    # Write results
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    # Log metrics
    validity_rate = (valid_count / len(results) * 100) if results else 0.0
    logger.info(f"\nInference complete:")
    logger.info(f"  Total samples: {len(results)}")
    logger.info(f"  Valid outputs: {valid_count}")
    logger.info(f"  Validity rate: {validity_rate:.1f}%")
    logger.info(f"  Results written to: {output_path}")
    
    if validity_rate < 80:
        logger.warning(f"⚠ Validity rate {validity_rate:.1f}% is below 80% threshold")
    
    return results


def main():
    """Main entry point."""
    logger.info("=" * 80)
    logger.info("Triplet-Abduction Inference (Qwen3-0.6B QLoRA)")
    logger.info("=" * 80)
    
    model, tokenizer = load_merged_model_and_tokenizer()
    run_inference(
        model,
        tokenizer,
        config.INFERENCE_INPUT_PATH,
        config.INFERENCE_OUTPUT_PATH,
    )


if __name__ == "__main__":
    main()
