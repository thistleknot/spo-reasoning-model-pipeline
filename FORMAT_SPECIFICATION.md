# Format Specification: Hybrid YAML/Markdown for Semantic Reasoning

**Status**: CANONICAL PRODUCTION STANDARD  
**Date**: 2026-05-03  
**Author**: Josep Hua  
**Rationale**: Clean, readable, LLM-friendly format that balances human readability with model expectations.

---

## Core Specification

### Input Format

```
"Quote text or statement here"

**Candidate NOT_ENTAILED (for negative inference):**
  - premise_1 | relation (tag, confidence=X) | object
  - premise_2 | relation (tag, confidence=Y) | object
```

**Components**:
- **Quote**: Original text or statement (in quotes)
- **Candidate NOT_ENTAILED header**: Markdown bold heading
- **Bullet list**: Indented 2 spaces, hyphen-space format (`  - `)
- **Triplet format**: `subject | relation (tag, confidence=score) | object`
  - `tag` = `observed` or `inferred`
  - `confidence` = float 0.0-1.0
  - All fields preserved for transparency

### Output Format

```
**Entailed Premises:**
  - premise | relation (confidence: X) | object
  - premise | relation (confidence: Y) | object

**Non-Entailed Premises:**
  - false_premise | relation (confidence: X) | object

**Conclusion:**
Text of conclusion or N/A if none
```

**Components**:
- **Entailed Premises**: Markdown heading, bullet list of true premises
- **Non-Entailed Premises**: Markdown heading, bullet list of false premises
- **Conclusion**: Markdown heading, reasoning text or explicit N/A
- **Formatting**: 2-space indent, bullet markers, confidence scores

---

## Design Principles

### 1. Markdown Over Brackets
- ❌ DO NOT use: `[ENTAILED]` / `[NON-ENTAILED]` / `[CONCLUSION]`
- ✅ DO use: `**Entailed Premises:**` / `**Non-Entailed Premises:**` / `**Conclusion:**`
- **Why**: Cleaner, more familiar to LLMs, human-readable structure

### 2. Bullet Lists Over Raw Text
- ❌ DO NOT write: `entailed_triplet_1\nentailed_triplet_2\n...`
- ✅ DO use: `  - triplet_1\n  - triplet_2\n...`
- **Why**: Explicit structure, token-efficient (2-3 lines per premise), clear boundaries

### 3. Explicit N/A for Empty Sections
- ❌ DO NOT leave empty: `**Non-Entailed Premises:**\n\n**Conclusion:**`
- ✅ DO write: `**Non-Entailed Premises:**\nN/A`
- **Why**: Prevents hallucinations, keeps things explicit, clear model expectations

### 4. Preserve Confidence Scores
- ❌ DO NOT drop: `premise | relation | object` (loses confidence)
- ✅ DO keep: `premise | relation (confidence: 0.95) | object`
- **Why**: Transparency, traceability, signal for model about certainty levels

### 5. Contrastive Context in Input
- **Candidate NOT_ENTAILED** MUST be in the **input** (not output)
- **Why**: Model learns to distinguish true from false before generating
- **Effect**: Negative inference capability (reasoning about what's false)

---

## Consistency Rules

### Indentation
```
  - (exactly 2 spaces, then hyphen, then space)
```

### Confidence Format
- Input: `(tag, confidence=0.95)` where tag ∈ {observed, inferred}
- Output: `(confidence: 0.95)` (tag optional if obvious from context)

### Empty Sections
```
N/A  (exactly this string, no variations like "none" or "N/A" or "n/a")
```

### Quote Markers
```
"quote in double quotes"  (preserve original quoting from source)
```

### Spacing
- Between sections: blank line
- Between entries: newline only (no blank line between bullets)

---

## Examples

### Example 1: Full Record
```
"Be yourself; everyone else is already taken."

**Candidate NOT_ENTAILED (for negative inference):**
  - social conformity | is (observed, confidence=1.0) | undesirable
  - everyone else | is (observed, confidence=1.0) | already taken

**Entailed Premises:**
  - people | are (observed, confidence=1.0) | unique individuals
  - copying others | is (observed, confidence=1.0) | redundant
  - authenticity | is (observed, confidence=1.0) | the only way to be oneself

**Non-Entailed Premises:**
  - social conformity | is (observed, confidence=1.0) | undesirable
  - everyone else | is (observed, confidence=1.0) | already taken

**Conclusion:**
One should embrace their own uniqueness and not attempt to imitate others.
```

### Example 2: Empty Non-Entailed Section
```
"The only way to do great work is to love what you do."

**Candidate NOT_ENTAILED (for negative inference):**
  - work | is_characterized_by (inferred, confidence=0.5) | difficulty

**Entailed Premises:**
  - great_work | is_enabled_by (observed, confidence=1.0) | loving_your_work
  - passion | is_inferred_to_be (inferred, confidence=0.8) | necessary_for_excellence

**Non-Entailed Premises:**
N/A

**Conclusion:**
Passion and love are necessary conditions for producing great work.
```

### Example 3: Empty Conclusion
```
"Silence is so freaking loud"

**Candidate NOT_ENTAILED (for negative inference):**
  - Volume | is (observed, confidence=1.0) | is measured in decibels
  - Sound | is (observed, confidence=1.0) | is an acoustic wave

**Entailed Premises:**
  - Loudness | is (inferred, confidence=0.5) | is a perceptual quality
  - Perception | is (inferred, confidence=0.5) | is subjective

**Non-Entailed Premises:**
  - Volume | is (observed, confidence=1.0) | is measured in decibels

**Conclusion:**
N/A
```

---

## Implementation

### Translation Functions
- `src/format_translator.py::plaintext_to_hybrid_yaml()` — Convert plaintext triplets to this format
- `src/format_translator.py::hybrid_yaml_to_plaintext()` — Reverse conversion
- `src/reformat_contrastive_hybrid.py` — Batch dataset transformation

### Production Datasets
- `data/train_contrastive_hybrid_clean_967.jsonl` — **USE THIS** (967 records in canonical format)
- `data/train_contrastive_clean_967.jsonl` — Legacy plaintext format (reference only)

### When Generating New Data
```bash
python src/reformat_contrastive_hybrid.py \
  --input upstream_data.jsonl \
  --output output_data.jsonl \
  --format hybrid
```

---

## Design Rationale

### Why This Format?

**For Humans**:
- ✅ Markdown headings are familiar and easy to scan
- ✅ Bullet lists provide clear visual structure
- ✅ Confidence scores add transparency
- ✅ Explicit N/A prevents confusion about missing sections

**For LLMs**:
- ✅ Consistent delimiters (`**heading**:` format)
- ✅ Structured entries (2-3 lines per premise)
- ✅ Token-efficient (not verbose like raw plaintext)
- ✅ Explicit boundaries (model knows exactly what to expect)
- ✅ Negative inference signal (contrastive context in input)

**For Robustness**:
- ✅ N/A avoids hallucinated entries
- ✅ Confidence scores enable uncertainty quantification
- ✅ Tag information (observed/inferred) provides reasoning signal
- ✅ Bidirectional translation preserves all information

---

## Non-Negotiable Rules

1. **Markdown over brackets**: Always use `**Heading:**` format
2. **2-space bullet indent**: Exactly `  - ` (2 spaces, hyphen, space)
3. **Explicit N/A**: Never leave sections empty or use placeholders
4. **Confidence preserved**: Always include confidence scores
5. **Contrastive in input**: NOT_ENTAILED context goes to model input, not output
6. **Triplet structure**: `subject | relation (tag, confidence=X) | object`

---

## Regression Testing

Before deploying changes:
1. Verify format against these rules
2. Check examples parse correctly
3. Test bidirectional translation (plaintext → hybrid → plaintext)
4. Validate N/A is explicit (not empty strings)
5. Confirm confidence scores are preserved

---

## Version History

| Date | Version | Changes | Status |
|------|---------|---------|--------|
| 2026-05-03 | 1.0 | Initial specification, MVP format finalized | CANONICAL |

---

## Summary

This is the **canonical production format** for semantic reasoning training data. It balances:
- **Readability** (Markdown structure, bullet lists)
- **Clarity** (explicit N/A, confidence scores)
- **Efficiency** (2-3 lines per premise, token-lean)
- **Model compatibility** (consistent delimiters, predictable structure)

Use this format for all new training data. Do not regress to plaintext `[BRACKET]` format.

**Last updated**: 2026-05-03  
**Maintained by**: Josep Hua  
**Status**: LOCKED (no changes without explicit user approval)
