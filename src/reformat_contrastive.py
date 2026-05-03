#!/usr/bin/env python3
"""
Reformat training data to include [NOT_ENTAILED] context as INPUT.

This adds contrastive reasoning context: the model sees which premises are false
before being asked to generate the entailed ones. This should improve reasoning quality.

Output format:
{
  "input_text": "Quote: ...\n\n[Candidate NOT_ENTAILED]\n...",
  "output_text": "[ENTAILED]\n...\n[NON-ENTAILED]\n...\n[CONCLUSION]\n..."
}
"""
import json
import sys
from pathlib import Path

def extract_triplets_from_output(output_text: str) -> dict:
    """Parse [ENTAILED] and [NON-ENTAILED] sections from output."""
    result = {"entailed": [], "non_entailed": [], "conclusion": ""}
    
    # Extract [ENTAILED] section
    entailed_start = output_text.find("[ENTAILED]")
    entailed_end = output_text.find("[NON-ENTAILED]")
    if entailed_start >= 0 and entailed_end >= 0:
        content = output_text[entailed_start + len("[ENTAILED]"):entailed_end].strip()
        result["entailed"] = [t.strip() for t in content.split("\n") if t.strip()]
    
    # Extract [NON-ENTAILED] section
    non_entailed_start = output_text.find("[NON-ENTAILED]")
    conclusion_start = output_text.find("[CONCLUSION]")
    if non_entailed_start >= 0 and conclusion_start >= 0:
        content = output_text[non_entailed_start + len("[NON-ENTAILED]"):conclusion_start].strip()
        result["non_entailed"] = [t.strip() for t in content.split("\n") if t.strip()]
    
    # Extract [CONCLUSION] section
    if conclusion_start >= 0:
        conclusion_end = output_text.find("[/CONCLUSION]")
        if conclusion_end < 0:
            conclusion_end = len(output_text)
        content = output_text[conclusion_start + len("[CONCLUSION]"):conclusion_end].strip()
        result["conclusion"] = content
    
    return result

def generate_negative_inference(entailed_triplet: str) -> str:
    """Generate a negation/false inference from an entailed triplet."""
    # Simple heuristic: negate the predicate or object
    # E.g., "X | is (observed) | Y" → "X | is_not (inferred) | Y"
    
    if " | " not in entailed_triplet:
        return None
    
    parts = entailed_triplet.split(" | ")
    if len(parts) != 3:
        return None
    
    subject = parts[0].strip()
    predicate_part = parts[1].strip()
    obj = parts[2].strip()
    
    # Extract tag and confidence
    if "(observed)" in predicate_part:
        # Change to inferred and negate
        predicate = predicate_part.replace("(observed)", "(inferred)").replace(" is ", " is_not ")
        return f"{subject} | {predicate} | {obj}"
    elif "(inferred)" in predicate_part:
        # Keep as inferred but add negation
        predicate = predicate_part.replace(" is ", " is_not ")
        return f"{subject} | {predicate} | {obj}"
    
    return None

def reformat_record(input_text: str, output_text: str) -> dict:
    """Add contrastive NOT_ENTAILED context to input."""
    triplets = extract_triplets_from_output(output_text)
    
    # Use existing non_entailed triplets, or generate negations from entailed
    candidate_not_entailed = triplets["non_entailed"]
    if not candidate_not_entailed and triplets["entailed"]:
        # Generate negations from first few entailed triplets
        for triplet in triplets["entailed"][:2]:
            negation = generate_negative_inference(triplet)
            if negation:
                candidate_not_entailed.append(negation)
    
    # Create input with contrastive context
    new_input = f"""{input_text}

[Candidate NOT_ENTAILED (for negative inference)]
"""
    
    if candidate_not_entailed:
        for neg in candidate_not_entailed:
            new_input += f"{neg}\n"
    else:
        new_input += "(none)\n"
    
    return {
        "input_text": new_input,
        "output_text": output_text,
    }

def main():
    input_path = Path("/tmp/triplet-abductive-native-rerun-20250501/output/train.jsonl")
    output_path = Path("/tmp/gen-qwen3-qlora/output/train_contrastive.jsonl")
    
    print(f"Reading from: {input_path}")
    print(f"Writing to: {output_path}")
    
    count = 0
    errors = 0
    
    with open(input_path, "r") as infile, open(output_path, "w") as outfile:
        for line_num, line in enumerate(infile, 1):
            try:
                rec = json.loads(line)
                new_rec = reformat_record(rec["input_text"], rec["output_text"])
                outfile.write(json.dumps(new_rec) + "\n")
                count += 1
                
                if line_num <= 3:
                    print(f"\n[Sample {line_num}]")
                    print(f"Quote: {rec['input_text'][:60]}")
                    print(f"Input added:\n{new_rec['input_text'][len(rec['input_text']):len(rec['input_text'])+150]}")
            
            except Exception as e:
                print(f"Error on line {line_num}: {e}")
                errors += 1
    
    print(f"\n✓ Reformatted {count} records")
    if errors:
        print(f"⚠ {errors} errors encountered")
    
    return 0 if errors == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
