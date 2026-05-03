import re

def compute_reward(text: str) -> float:
    """Compute reward for YAML triplet structure."""
    if not text or not isinstance(text, str):
        return 0.0
    
    score = 0.5
    has_conclusion = "conclusion:" in text
    has_reasoning = "reasoning:" in text
    has_confidence = "confidence:" in text
    
    fields_present = sum([has_conclusion, has_reasoning, has_confidence])
    score -= (3 - fields_present) * 0.2
    
    if has_confidence:
        conf_match = re.search(r"confidence:\s*([\d.]+)", text)
        if conf_match:
            try:
                conf_val = float(conf_match.group(1))
                if 0.0 <= conf_val <= 1.0:
                    score += 0.15
                else:
                    score -= 0.2
            except:
                score -= 0.1
    
    if "<|assistant|>" in text:
        score -= 0.3
    newline_count = text.count("\n")
    if newline_count > 10 and not has_conclusion:
        score -= 0.2
    
    if all([has_conclusion, has_reasoning, has_confidence]) and newline_count <= 5:
        score += 0.2
    
    return max(0.0, min(1.0, score))
