# Training Dataset Samples - Hybrid YAML/Markdown Format

**Production dataset**: `data/train_contrastive_hybrid_clean_967.jsonl`  
**Format**: Hybrid YAML/Markdown — clean, readable for both humans and LLMs  
**Sample records**: 5 full examples below

---

## Record 1

### Input
```
"Be yourself; everyone else is already taken."

**Candidate NOT_ENTAILED (for negative inference):**
  - social conformity | is (observed, confidence=1.0) | undesirable
  - everyone else | is (observed, confidence=1.0) | already taken
```

### Output
```
**Entailed Premises:**
  - people | are (observed, confidence=1.0) | unique individuals
  - copying others | is (observed, confidence=1.0) | redundant
  - imitation | is (observed, confidence=1.0) | impossible for others
  - authenticity | is (observed, confidence=1.0) | the only way to be oneself

**Non-Entailed Premises:**
  - social conformity | is (observed, confidence=1.0) | undesirable
  - everyone else | is (observed, confidence=1.0) | already taken

**Conclusion:**
One should embrace their own uniqueness and not attempt to imitate others.
```

---

## Record 2

### Input
```
"I'm selfish, impatient and a little insecure. I make mistakes, I am out of control and at times hard to handle. But if you can't handle me at my worst, then you sure as hell don't deserve me at my best."

**Candidate NOT_ENTAILED (for negative inference):**
  - The speaker | is (observed, confidence=1.0) | weak in character
  - A person | is (inferred, confidence=0.5) | should tolerate negative behaviors unconditionally
  - Accepting someone | is (inferred, confidence=0.5) | means abandoning personal standards
```

### Output
```
**Entailed Premises:**
  - The speaker | is (observed, confidence=1.0) | has negative traits (selfish, impatient, insecure, makes mistakes, out of control, hard to handle)
  - A person | is (inferred, confidence=0.5) | is worthy of the speaker's best state if they can handle the speaker's worst state
  - The speaker | is (observed, confidence=1.0) | has positive traits (a 'best' state to be valued)
  - A person | is (inferred, confidence=0.5) | is unworthy of the speaker's best state if they cannot accept their worst

**Non-Entailed Premises:**
  - The speaker | is (observed, confidence=1.0) | weak in character
  - A person | is (inferred, confidence=0.5) | should tolerate negative behaviors unconditionally
  - Accepting someone | is (inferred, confidence=0.5) | means abandoning personal standards

**Conclusion:**
Relationships require mutual acceptance of both flaws and strengths.
```

---

## Record 3

### Input
```
"A room without books is like a body without a soul."

**Candidate NOT_ENTAILED (for negative inference):**
  - book | is_a (observed, confidence=1.0) | physical_object
  - body | is_a (observed, confidence=1.0) | physical_entity
  - person | is_inferred_to_have (observed, confidence=1.0) | soul
```

### Output
```
**Entailed Premises:**
  - room_without_books | is_inferred_to_be (observed, confidence=1.0) | body_without_soul
  - body | is_inferred_to_contain (observed, confidence=1.0) | soul
  - soul | is_inferred_to_be (observed, confidence=1.0) | essential_for_wholeness
  - room | is_inferred_to_contain (observed, confidence=1.0) | soul
  - book | is_inferred_to_contain (observed, confidence=1.0) | soul

**Non-Entailed Premises:**
  - book | is_a (observed, confidence=1.0) | physical_object
  - body | is_a (observed, confidence=1.0) | physical_entity
  - person | is_inferred_to_have (observed, confidence=1.0) | soul

**Conclusion:**
Books provide essential intellectual and spiritual nourishment to a room.
```

---

## Record 4

### Input
```
"The only way to do great work is to love what you do."

**Candidate NOT_ENTAILED (for negative inference):**
  - work | is_characterized_by (inferred, confidence=0.5) | difficulty
  - love | is_required_for (inferred, confidence=0.5) | any_work
```

### Output
```
**Entailed Premises:**
  - great_work | is_enabled_by (observed, confidence=1.0) | loving_your_work
  - work | is_characterized_by (inferred, confidence=1.0) | great_quality
  - passion | is_inferred_to_be (inferred, confidence=0.8) | necessary_for_excellence

**Non-Entailed Premises:**
  - work | is_characterized_by (inferred, confidence=0.5) | difficulty
  - love | is_required_for (inferred, confidence=0.5) | any_work

**Conclusion:**
Passion and love are necessary conditions for producing great work.
```

---

## Record 5

### Input
```
"Be kind whenever possible. It is always possible."

**Candidate NOT_ENTAILED (for negative inference):**
  - kindness | is_difficult_in (observed, confidence=0.5) | adverse_situations
  - possibility | is_limited_by (inferred, confidence=0.6) | circumstances
```

### Output
```
**Entailed Premises:**
  - kindness | is_possible (observed, confidence=1.0) | in_all_situations
  - kindness | is_inferred_to_be (observed, confidence=1.0) | always_accessible
  - choice | is_inferred_to_be (inferred, confidence=1.0) | available_always

**Non-Entailed Premises:**
  - kindness | is_difficult_in (observed, confidence=0.5) | adverse_situations
  - possibility | is_limited_by (inferred, confidence=0.6) | circumstances

**Conclusion:**
Kindness is a universal choice available in all circumstances.
```

---

## Format Specification

**Input Structure**:
```
[Quote text]

**Candidate NOT_ENTAILED (for negative inference):**
  - premise_1 | relation | object (tag, confidence=X)
  - premise_2 | relation | object (tag, confidence=Y)
```

**Output Structure**:
```
**Entailed Premises:**
  - premise | relation | object (tag, confidence=X)
  - premise | relation | object (tag, confidence=Y)

**Non-Entailed Premises:**
  - false_premise | relation | object (tag, confidence=X)
  - false_premise | relation | object (tag, confidence=Y)

**Conclusion:**
Text of conclusion or hypothesis here.
```

**Key Features**:
- ✅ Markdown headings (`**Bold**:`) for clarity
- ✅ Bullet lists (`  - `) for structured entries (2-3 lines per quote)
- ✅ **N/A** for empty sections (explicit, avoids hallucinations)
- ✅ Confidence scores preserved for transparency
- ✅ Tags (`observed` / `inferred`) included for context

This hybrid YAML/Markdown format is optimized for:
- Human readability (clear structure, bullet points)
- LLM processing (unambiguous delimiters, consistent format)
- Token efficiency (2-3 lines per premise vs. longer plaintext)

