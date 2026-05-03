"""
Format translation layer: plaintext triplets ↔ hybrid YAML/Markdown format.

This module converts between two formats:
1. Plaintext triplets (current): [ENTAILED]\npremise | relation | object\n...
2. Hybrid YAML/Markdown (target): Cleaner, more readable for LLMs and humans

The hybrid format uses Markdown headings with YAML-like structure for clarity.
"""

def triplets_to_hybrid_yaml(triplet_list: list[str]) -> str:
    """Convert plaintext triplets to hybrid YAML/Markdown list format.
    
    Input: ["premise_1 | relation | object (confidence: 0.9)", ...]
    Output: Markdown bullet list with structured format
    
    Returns "N/A" if empty to avoid hallucinations.
    """
    if not triplet_list or not any(t.strip() for t in triplet_list):
        return "N/A"
    
    lines = []
    for triplet in triplet_list:
        if triplet.strip():
            lines.append(f"  - {triplet.strip()}")
    
    return "\n".join(lines) if lines else "N/A"


def plaintext_to_hybrid_yaml(input_text: str, output_text: str) -> dict:
    """Convert plaintext triplet format to hybrid YAML/Markdown format.
    
    Args:
        input_text: Model input with quote and [Candidate NOT_ENTAILED] section
        output_text: Model output with [ENTAILED]/[NON-ENTAILED]/[CONCLUSION] sections
    
    Returns:
        dict with transformed input and output
    """
    # Extract quote (everything before [Candidate NOT_ENTAILED])
    quote_end = input_text.find("[Candidate NOT_ENTAILED")
    quote = input_text[:quote_end].strip() if quote_end > 0 else input_text
    
    # Extract candidate NOT_ENTAILED premises
    candidate_start = input_text.find("[Candidate NOT_ENTAILED")
    candidate_premises = []
    if candidate_start >= 0:
        candidate_section = input_text[candidate_start + len("[Candidate NOT_ENTAILED"):]
        # Extract until end or next marker
        lines = candidate_section.split("\n")
        for line in lines[1:]:  # Skip header
            line = line.strip()
            if line and not line.startswith("["):
                candidate_premises.append(line)
    
    # Extract sections from output
    entailed = []
    non_entailed = []
    conclusion = ""
    
    # Parse [ENTAILED]
    ent_start = output_text.find("[ENTAILED]")
    ent_end = output_text.find("[NON-ENTAILED]")
    if ent_start >= 0 and ent_end >= 0:
        ent_content = output_text[ent_start + len("[ENTAILED]"):ent_end]
        entailed = [t.strip() for t in ent_content.split("\n") if t.strip()]
    
    # Parse [NON-ENTAILED]
    non_start = output_text.find("[NON-ENTAILED]")
    con_start = output_text.find("[CONCLUSION]")
    if non_start >= 0 and con_start >= 0:
        non_content = output_text[non_start + len("[NON-ENTAILED]"):con_start]
        non_entailed = [t.strip() for t in non_content.split("\n") if t.strip()]
    
    # Parse [CONCLUSION]
    if con_start >= 0:
        con_end = output_text.find("[/CONCLUSION]")
        if con_end < 0:
            con_end = len(output_text)
        conclusion = output_text[con_start + len("[CONCLUSION]"):con_end].strip()
    
    # Build new input with hybrid format
    new_input = f"""{quote}

**Candidate NOT_ENTAILED (for negative inference):**
{triplets_to_hybrid_yaml(candidate_premises)}
"""
    
    # Build new output with hybrid format
    new_output = f"""**Entailed Premises:**
{triplets_to_hybrid_yaml(entailed)}

**Non-Entailed Premises:**
{triplets_to_hybrid_yaml(non_entailed)}

**Conclusion:**
{conclusion if conclusion.strip() else 'N/A'}
"""
    
    return {
        "input_text": new_input,
        "output_text": new_output
    }


def hybrid_yaml_to_plaintext(input_text: str, output_text: str) -> dict:
    """Reverse translation: hybrid YAML/Markdown → plaintext triplets.
    
    For compatibility with systems that expect plaintext format.
    """
    # Extract quote
    quote_end = input_text.find("**Candidate")
    quote = input_text[:quote_end].strip() if quote_end > 0 else input_text
    
    # Extract premises from Markdown bullet lists
    def extract_bullet_list(section_text: str) -> list[str]:
        lines = section_text.split("\n")
        premises = []
        for line in lines:
            line = line.strip()
            if line.startswith("- "):
                premises.append(line[2:].strip())
        return premises
    
    # Parse output sections
    candidate_section = input_text[input_text.find("**Candidate"):] if "**Candidate" in input_text else ""
    entailed_section = output_text[output_text.find("**Entailed"):output_text.find("**Non-Entailed")] if "**Entailed" in output_text else ""
    non_entailed_section = output_text[output_text.find("**Non-Entailed"):output_text.find("**Conclusion")] if "**Non-Entailed" in output_text else ""
    conclusion_section = output_text[output_text.find("**Conclusion"):] if "**Conclusion" in output_text else ""
    
    # Extract premises
    candidate_premises = extract_bullet_list(candidate_section)
    entailed = extract_bullet_list(entailed_section)
    non_entailed = extract_bullet_list(non_entailed_section)
    conclusion = conclusion_section.replace("**Conclusion:**", "").strip()
    if conclusion == "N/A":
        conclusion = ""
    
    # Build plaintext format
    new_input = f"""{quote}

[Candidate NOT_ENTAILED (for negative inference)]
{chr(10).join(candidate_premises)}
"""
    
    new_output = f"""[ENTAILED]
{chr(10).join(entailed)}

[NON-ENTAILED]
{chr(10).join(non_entailed)}

[CONCLUSION]
{conclusion}
"""
    
    return {
        "input_text": new_input,
        "output_text": new_output
    }
