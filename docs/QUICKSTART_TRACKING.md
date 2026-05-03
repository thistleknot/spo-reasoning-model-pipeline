# Quick Reference: Holdout & Dataset Tracking

## TL;DR: Which Quotes Were Held Out?

**10 holdout quotes used for validation (NOT in training dataset):**

1. "By the pricking of my thumbs, Something wicked this way comes."
2. "First they ignore you. Then they ridicule you. And then they attack you."
3. "Curiouser and curiouser!"
4. "Remember: the time you feel lonely is the time you most need to be by yourself."
5. "If he's not calling you, it's because you are not on his mind."
6. "When we're incomplete, we're always searching for somebody to complete us."
7. "Don't touch any of my weapons without my permission."
8. "Saying 'I notice you're a nerd' is like saying you'd rather be intelligent than stupid."
9. "The so-called 'psychotically depressed' person doesn't do so out of hopelessness."
10. "I've been through some terrible things in my life, some of which actually happened."

**Training dataset:** `output/train_contrastive_clean_967.jsonl` (967 records, NO holdouts)

---

## Files for Tracking

| File | Purpose | Quick Link |
|------|---------|-----------|
| `DATASET_METADATA_TRACKING.md` | Full explanation of filtering & mapping | Read this for complete understanding |
| `HOLDOUT_MAPPING.csv` | Simple CSV: quote → dataset_status | Use for scripting/import |
| `output/holdout_validation_10sample.json` | Validation JSON (index, quote, has_context) | Raw data format |
| `output/holdout_contrastive_results.json` | Inference results from holdouts | Proof of concept |

---

## Key Facts

✓ **967 production records** have contrastive [Candidate NOT_ENTAILED] context  
✓ **10 holdout quotes** were excluded from training and tested separately  
✓ **4 primary holdouts** used for core validation (indices 1-4 above)  
✓ **6 additional holdouts** for supplementary validation (indices 5-10 above)  
✓ **All holdouts verified** to receive contrastive context during inference  

---

## Dataset Composition

```
Upstream: 2,001 records
  ↓ (keep only records with non_entailed triplets)
Production: 967 records ← train_contrastive_clean_967.jsonl
Holdout: 10 records ← validation set
Unused: 1,024 records (no non_entailed triplets to inject)
```

---

## How to Find/Use Holdout Info

**In code:**
```python
import json

# Load the validation metadata
with open("output/holdout_validation_10sample.json") as f:
    holdouts = json.load(f)
    
for record in holdouts:
    print(f"Quote #{record['index']}: {record['quote']}")
    print(f"  Received contrastive context: {record['has_contrastive_context']}")
```

**In spreadsheet (Excel/Google Sheets):**
- Open `HOLDOUT_MAPPING.csv` → Full mapping of all quotes

**For documentation:**
- Read `DATASET_METADATA_TRACKING.md` → Complete explanation

---

## Proof of Holdout Separation

- Production dataset: `output/train_contrastive_clean_967.jsonl` — does NOT contain any of the 10 holdout quotes
- Validation logs: `output/holdout_validation_10sample.json` — lists the exact 10 quotes
- These are mutually exclusive sets (holdouts are reserved for testing, not training)

