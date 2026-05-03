"""JSON extraction and schema validation for triplet-abduction inference outputs."""
import json
import re
from typing import Optional, Tuple


def extract_json_from_response(text: str) -> Optional[dict]:
    """Extract JSON object from LLM response.
    
    Handles markdown fences and recovers from truncated output.
    
    Args:
        text: Raw model output after <|assistant|> marker
        
    Returns:
        Parsed dict if valid JSON found, None otherwise.
    """
    if not text or not isinstance(text, str):
        return None
    
    # Strip markdown fences
    text = re.sub(r'^```(?:json)?\s*\n?', '', text.strip())
    text = re.sub(r'\n?```\s*$', '', text.strip())
    
    # Find JSON object boundaries
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or start >= end:
        return None
    
    json_str = text[start:end+1]
    try:
        obj = json.loads(json_str)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, ValueError):
        return None


def validate_triplet_structure(triplet: dict) -> Tuple[bool, Optional[str]]:
    """Validate a single triplet object.
    
    Preconditions:
        triplet must be a dict with exactly 5 fields.
        
    Guarantees:
        Returns (True, None) if valid.
        Returns (False, error_msg) if invalid, error_msg describes the issue.
        
    Args:
        triplet: A triplet object {subject, predicate, predicate_tag, confidence, object}
        
    Returns:
        (is_valid, error_msg) tuple
    """
    if not isinstance(triplet, dict):
        return False, f"triplet is not dict, got {type(triplet).__name__}"
    
    required_fields = {'subject', 'predicate', 'predicate_tag', 'confidence', 'object'}
    missing = required_fields - triplet.keys()
    if missing:
        return False, f"triplet missing fields: {missing}"
    
    # Check subject, predicate, object are strings
    for field in ['subject', 'predicate', 'object']:
        if not isinstance(triplet[field], str):
            return False, f"triplet['{field}'] must be string, got {type(triplet[field]).__name__}"
        if not triplet[field].strip():
            return False, f"triplet['{field}'] is empty string"
    
    # Check predicate_tag is valid enum
    if triplet['predicate_tag'] not in ('observed', 'inferred'):
        return False, f"predicate_tag must be 'observed' or 'inferred', got '{triplet['predicate_tag']}'"
    
    # Check confidence is float in [0, 1]
    if not isinstance(triplet['confidence'], (int, float)):
        return False, f"confidence must be number, got {type(triplet['confidence']).__name__}"
    
    if not 0.0 <= triplet['confidence'] <= 1.0:
        return False, f"confidence must be in [0.0, 1.0], got {triplet['confidence']}"
    
    return True, None


def validate_triplet_list(triplets: list, list_name: str) -> Tuple[bool, Optional[str]]:
    """Validate a list of triplet objects.
    
    Args:
        triplets: List to validate
        list_name: Name for error messages (e.g., 'entailed_triplets')
        
    Returns:
        (is_valid, error_msg) tuple
    """
    if not isinstance(triplets, list):
        return False, f"{list_name} must be list, got {type(triplets).__name__}"
    
    for i, triplet in enumerate(triplets):
        is_valid, error_msg = validate_triplet_structure(triplet)
        if not is_valid:
            return False, f"{list_name}[{i}]: {error_msg}"
    
    return True, None


def validate_full_schema(obj: dict) -> Tuple[bool, Optional[str]]:
    """Validate complete inference output schema.
    
    Preconditions:
        obj must be a dict with exactly 3 keys: entailed_triplets, non_entailed_triplets, conclusion.
        
    Guarantees:
        Returns (True, None) if schema is valid.
        Returns (False, error_msg) if any field is invalid.
        
    Args:
        obj: Parsed JSON object from extract_json_from_response()
        
    Returns:
        (is_valid, error_msg) tuple
    """
    if not isinstance(obj, dict):
        return False, f"Root must be dict, got {type(obj).__name__}"
    
    required_keys = {'entailed_triplets', 'non_entailed_triplets', 'conclusion'}
    missing = required_keys - obj.keys()
    if missing:
        return False, f"Missing keys: {missing}"
    
    # Validate entailed_triplets
    is_valid, error_msg = validate_triplet_list(obj['entailed_triplets'], 'entailed_triplets')
    if not is_valid:
        return False, error_msg
    
    # Validate non_entailed_triplets
    is_valid, error_msg = validate_triplet_list(obj['non_entailed_triplets'], 'non_entailed_triplets')
    if not is_valid:
        return False, error_msg
    
    # Validate conclusion is non-empty string
    if not isinstance(obj['conclusion'], str):
        return False, f"conclusion must be string, got {type(obj['conclusion']).__name__}"
    
    if not obj['conclusion'].strip():
        return False, "conclusion is empty string"
    
    return True, None


def extract_and_validate(text: str) -> Tuple[Optional[dict], Optional[str]]:
    """Extract and validate JSON from response in one call.
    
    Args:
        text: Raw model output
        
    Returns:
        (parsed_obj, error_msg) where:
        - If valid: (obj, None)
        - If invalid: (None, error_msg)
    """
    obj = extract_json_from_response(text)
    if obj is None:
        return None, "Failed to extract JSON from response"
    
    is_valid, error_msg = validate_full_schema(obj)
    if not is_valid:
        return None, error_msg
    
    return obj, None
