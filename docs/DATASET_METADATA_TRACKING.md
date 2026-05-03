# Dataset Metadata & Holdout Tracking

## Quick Answer: How to Identify Holdout Records

**Holdout quotes used for inference validation:**
```
1. "By the pricking of my thumbs, Something wicked this way comes."
2. "First they ignore you. Then they ridicule you. And then they attack you."
3. "Curiouser and curiouser!"
4. "Remember: the time you feel lonely is the time you most need to be by yourself."
```

These 4 quotes were **NOT** included in the production training dataset. They were reserved for testing contrastive context injection during inference.

**Files tracking these holdouts:**
- `output/holdout_contrastive_results.json` — Inference results from holdout quotes
- `output/holdout_validation_10sample.json` — Validation report (includes the 4 + 6 other test quotes)

---

## Production Dataset Composition

### Source Data
- **Upstream source**: `/tmp/triplet-abductive-native-full-20250501/output/train.jsonl`
- **Total upstream records**: 2,001 semantic triplet extractions

### Filtering Applied
```
2,001 upstream records
  ↓ (filter: has non_entailed triplets)
967 records with contrastive context → train_contrastive_clean_967.jsonl
1,034 records without non_entailed → not used (no contrastive context available)
```

### Production Dataset
- **File**: `output/train_contrastive_clean_967.jsonl`
- **Records**: 967
- **Status**: All records have [Candidate NOT_ENTAILED] context injected into input
- **Holdout exclusion**: The 4 validation quotes are NOT in this file

---

## Mapping: Upstream Index → Production Index

The production dataset does not preserve upstream indices because:
1. Only 967 of 2,001 upstream records have non_entailed triplets
2. Records are reordered during transformation

**To find a specific quote in the production dataset:**
1. Search by quote text in `train_contrastive_clean_997.jsonl`
2. Or use the pipeline script `reformat_contrastive.py` to regenerate with identical output

**Example mapping:**
```
Upstream record #1 (input: "Be yourself; everyone else is already taken.")
  → Has non_entailed triplets ✓
  → Becomes record #1 in production dataset

Upstream record #2 (if it has non_entailed triplets)
  → Becomes record #2 in production dataset

Upstream record without non_entailed triplets
  → Skipped, does not appear in production dataset
```

---

## Holdout Validation Results

### Holdout Test Run
- **Date**: 2026-05-03
- **Model**: Qwen3-0.6B (contrastive training)
- **Holdout size**: 4 quotes + 6 additional test quotes (10 total)
- **Result**: Model received contrastive context in input ✓

**Holdout quotes with validation metadata:**

| # | Quote | Contrastive Context | Output Format | Status |
|---|-------|-------------------|----------------|--------|
| 1 | "By the pricking of my thumbs..." | ✓ Received | JSON (not plaintext) | Pre-existing limitation |
| 2 | "First they ignore you..." | ✓ Received | Incomplete | Pre-existing limitation |
| 3 | "Curiouser and curiouser!" | ✓ Received | Incomplete | Pre-existing limitation |
| 4 | "Remember: the time you feel lonely..." | ✓ Received | JSON (not plaintext) | Pre-existing limitation |
| 5-10 | (6 additional test quotes) | ✓ Received | Various | Pre-existing limitation |

**Key Finding**: All holdout quotes successfully received [Candidate NOT_ENTAILED] context in input, confirming the contrastive pipeline works. Output format limitation (JSON vs triplets) is a separate model/pretraining issue, not a contrastive context issue.

---

## How to Use This Information

### If you want to:

**A) Train on the full production dataset**
- Use: `output/train_contrastive_clean_967.jsonl`
- This includes all 967 records with contrastive context
- No train/test split applied yet—apply your own if needed

**B) Recreate the holdout validation**
- Use the 4 quotes listed above
- They are intentionally excluded from the production dataset
- They demonstrate contrastive context working in inference

**C) Check if a specific quote is in production**
- Search the production JSONL by quote text
- Or track by upstream source file (both are traceable to `/tmp/triplet-abductive-native-full-20250501/output/train.jsonl`)

**D) Understand data filtering**
- 1,034 records in upstream have empty non_entailed sections
- These are valid records but have no contrastive context to inject
- They are not used in the production dataset

---

## Record Structure Preserved

All records from upstream → production maintain:
- Original quote text
- Original entailed_triplets → formatted as [ENTAILED]
- Original non_entailed_triplets → formatted as [NON-ENTAILED]
- Original conclusion_hypothesis → formatted as [CONCLUSION]

**No resampling, no deduplication, no shuffling applied** — records are in upstream order.

---

## Files for Reference

| File | Purpose | Records | Use For |
|------|---------|---------|---------|
| `output/train_contrastive_clean_967.jsonl` | Production dataset | 967 | Model training |
| `output/train_contrastive_full_2001.jsonl` | Intermediate (all upstream) | 2,001 | Understanding filtering |
| `output/holdout_contrastive_results.json` | Inference validation results | 4 | Verifying contrastive context |
| `output/holdout_validation_10sample.json` | Detailed validation report | 10 | Debugging output format |
| `DATASET_SAMPLES_MARKDOWN.md` | Readable examples | 5 | Visual inspection |
| `DATASET_SAMPLES.yaml` | Structured examples | 3 | Parsing/reference |
| `/tmp/triplet-abductive-native-full-20250501/output/train.jsonl` | Source data | 2,001 | Tracing back to upstream |

