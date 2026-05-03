#!/usr/bin/env python3
"""
Reformat training data with hybrid YAML/Markdown format.

Transforms upstream JSON triplets to hybrid YAML/Markdown plaintext format
with contrastive NOT_ENTAILED context injected into input.

Output format (hybrid YAML/Markdown):
{
  "input_text": "Quote\n\n**Candidate NOT_ENTAILED (for negative inference):**\n  - premise...",
  "output_text": "**Entailed Premises:**\n  - premise...\n\n**Non-Entailed Premises:**\n  - premise...\n\n**Conclusion:**\n..."
}
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, '/home/user/spo-reasoning-model-pipeline/src')
from format_translator import plaintext_to_hybrid_yaml

def extract_triplets_from_json_output(output_text: str) -> dict:
    """Parse JSON-structured triplets from upstream output."""
    result = {"entailed": [], "non_entailed": [], "conclusion": ""}
    try:
        output_json = json.loads(output_text)
        
        # Extract entailed triplets
        if "entailed_triplets" in output_json:
            for triplet in output_json["entailed_triplets"]:
                s = triplet.get("subject", "")
                p = triplet.get("predicate", "")
                t = triplet.get("predicate_tag", "observed")
                c = triplet.get("confidence", 1.0)
                o = triplet.get("object", "")
                result["entailed"].append(f"{s} | {p} ({t}, confidence={c}) | {o}")
        
        # Extract non-entailed triplets
        if "non_entailed_triplets" in output_json:
            for triplet in output_json["non_entailed_triplets"]:
                s = triplet.get("subject", "")
                p = triplet.get("predicate", "")
                t = triplet.get("predicate_tag", "observed")
                c = triplet.get("confidence", 1.0)
                o = triplet.get("object", "")
                result["non_entailed"].append(f"{s} | {p} ({t}, confidence={c}) | {o}")
        
        # Extract conclusion
        if "conclusion_hypothesis" in output_json:
            result["conclusion"] = output_json["conclusion_hypothesis"]
        
    except (json.JSONDecodeError, TypeError):
        pass
    
    return result


def reformat_to_plaintext(input_text: str, output_text: str) -> dict:
    """Convert JSON output to intermediate plaintext format."""
    triplets = extract_triplets_from_json_output(output_text)
    
    # Use existing non_entailed triplets as candidate NOT_ENTAILED
    candidate_not_entailed = triplets["non_entailed"]
    
    # Create input with contrastive context
    new_input = f"""{input_text}

[Candidate NOT_ENTAILED (for negative inference)]
"""
    
    if candidate_not_entailed:
        for triplet in candidate_not_entailed:
            new_input += f"{triplet}\n"
    else:
        new_input += "(none)\n"
    
    # Create output with plaintext sections
    new_output = "[ENTAILED]\n"
    for triplet in triplets["entailed"]:
        new_output += f"{triplet}\n"
    
    new_output += "\n[NON-ENTAILED]\n"
    for triplet in triplets["non_entailed"]:
        new_output += f"{triplet}\n"
    
    new_output += "\n[CONCLUSION]\n"
    new_output += triplets["conclusion"]
    
    return {
        "input_text": new_input,
        "output_text": new_output
    }


def process_upstream_jsonl(input_file: str, output_file: str, format_output: str = "hybrid"):
    """Transform upstream JSONL to training format.
    
    Args:
        input_file: Path to upstream JSONL (JSON-structured triplets)
        output_file: Path to output JSONL
        format_output: "hybrid" for YAML/Markdown, "plaintext" for original
    """
    records_processed = 0
    records_with_context = 0
    records_without_context = 0
    
    with open(input_file) as infile, open(output_file, "w") as outfile:
        for line in infile:
            try:
                record = json.loads(line)
                input_text = record.get("input_text", "")
                output_text = record.get("output_text", "")
                
                # Convert to plaintext first
                plaintext_record = reformat_to_plaintext(input_text, output_text)
                
                # Convert to requested format
                if format_output == "hybrid":
                    final_record = plaintext_to_hybrid_yaml(
                        plaintext_record["input_text"],
                        plaintext_record["output_text"]
                    )
                else:
                    final_record = plaintext_record
                
                # Check if contrastive context present
                if "N/A" not in final_record["input_text"]:
                    records_with_context += 1
                else:
                    records_without_context += 1
                
                outfile.write(json.dumps(final_record) + "\n")
                records_processed += 1
                
                if records_processed % 100 == 0:
                    print(f"Processed {records_processed} records...", file=sys.stderr)
            
            except Exception as e:
                print(f"Error processing record: {e}", file=sys.stderr)
    
    print(f"Processed: {records_processed} total")
    print(f"  With contrastive context: {records_with_context}")
    print(f"  Without contrastive context: {records_without_context}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Transform upstream JSONL to training format")
    parser.add_argument("--input", required=True, help="Upstream JSONL file")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--format", choices=["hybrid", "plaintext"], default="hybrid",
                        help="Output format (hybrid=YAML/Markdown, plaintext=original)")
    
    args = parser.parse_args()
    process_upstream_jsonl(args.input, args.output, args.format)
