# SPO Reasoning Model Pipeline

**MVP: Semantic Premise Ordering model with contrastive learning for reasoning.**

This pipeline trains a semantic reasoning model (Qwen3-0.6B with QLoRA) on contrastive NOT_ENTAILED premises, teaching it to distinguish true from false conclusions through negative inference.

---

## Quick Start

### Prerequisites
```bash
pip install transformers peft bitsandbytes torch pydantic optuna
```

### Train Model
```bash
cd src
python train_final.py \
  --data_path ../data/train_contrastive_clean_967.jsonl \
  --model_id Qwen/Qwen3-0.6B \
  --output_dir ../output/model \
  --num_epochs 3
```

### Run Inference
```bash
python infer_constrained.py \
  --quote "Your quote here" \
  --model_dir ../output/model
```

---

## Project Structure

```
spo-reasoning-model-pipeline/
├── src/
│   ├── config.py                    # Configuration (model, paths, hyperparams)
│   ├── data.py                      # Dataset loading & preprocessing
│   ├── trainer.py                   # Training loop with eval
│   ├── model.py                     # Model wrapper (QLoRA)
│   ├── objective.py                 # Optuna hyperparameter search objective
│   ├── search.py                    # Optuna search orchestration
│   ├── infer.py                     # Basic inference
│   ├── infer_constrained.py         # Constrained generation
│   ├── infer_schemas.py             # Schema validation for outputs
│   ├── train_final.py               # End-to-end training script
│   ├── train_spo_rl.py              # RL-based training (SPO/ordered pairs)
│   ├── reformat_contrastive.py      # Dataset transformation: JSON → plaintext
│   └── reward_model.py              # Reward scoring for outputs
├── data/
│   └── train_contrastive_clean_967.jsonl    # Production dataset (967 records)
├── output/
│   ├── best_params.json              # Optuna-tuned hyperparameters
│   └── best_params_metadata.json     # Search metadata
├── docs/
│   ├── HOLDOUT_VALIDATION_REPORT.md  # Comprehensive validation report
│   ├── DATASET_METADATA_TRACKING.md  # Dataset filtering & mapping
│   ├── HOLDOUT_MAPPING.csv           # 10 holdout quotes
│   ├── DATASET_SAMPLES_MARKDOWN.md   # 5 training examples (readable)
│   ├── DATASET_SAMPLES.yaml          # 3 training examples (YAML)
│   └── QUICKSTART_TRACKING.md        # Quick reference
├── README.md                         # This file
├── .gitignore
└── LICENSE
```

---

## Dataset

### Production Dataset: `data/train_contrastive_clean_967.jsonl`

- **Records**: 967 semantic triplet extractions
- **Source**: Upstream semantic triplet extraction pipeline
- **Format**: Plaintext with contrastive NOT_ENTAILED context

**Record Structure**:
```json
{
  "input_text": "\"Quote here...\"\n\n[Candidate NOT_ENTAILED (for negative inference)]\npremise_1 | relation | object\npremise_2 | relation | object",
  "output_text": "[ENTAILED]\npremise | relation | object\n\n[NON-ENTAILED]\nfalse_premise | relation | object\n\n[CONCLUSION]\nReasoning text here"
}
```

### Data Filtering

```
Upstream: 2,001 records
  ↓ (keep only records with non_entailed triplets)
Production: 967 records → train_contrastive_clean_967.jsonl ✓
Unused: 1,034 records (no non_entailed context available)
```

---

## Training

### Best Hyperparameters (from Optuna Trial 3)

```json
{
  "lora_r": 32,
  "lora_alpha": 64,
  "target_modules": "qkv",
  "learning_rate": 0.0001015066704592858,
  "lr_scheduler_type": "linear",
  "warmup_ratio": 0.009757738947791927,
  "lora_dropout": 0.14233283058799998,
  "weight_decay": 0.09656320330745594,
  "max_grad_norm": 2.482672839914445
}
```

### Training Results

| Metric | Value |
|--------|-------|
| Optuna Eval Loss | 1.1910 |
| Final Training Eval Loss | 1.0718 |
| Improvement | -10% |
| Training Epochs | 1.0 |
| Final Token Accuracy | 78.2% |
| Final Entropy | 1.1294 |

---

## Holdout Validation

**10 holdout quotes** (reserved for testing, NOT in training dataset):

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

**All holdouts verified to receive [Candidate NOT_ENTAILED] context during inference** ✓

See `docs/HOLDOUT_VALIDATION_REPORT.md` for full details including original ↔ inferred comparisons.

### What this holdout validation does and does not show

- **What it shows**: the inference path successfully injects the contrastive
  `[Candidate NOT_ENTAILED]` context for unseen quotes, and the trained model
  responds to that prompt shape.
- **What it does not show**: a strong held-out semantic reasoning score against
  task ground truth. The 10-quote holdout in this repo was used primarily as a
  format/plumbing validation surface, not as a benchmark with authoritative
  reference answers for reasoning quality.
- **Implication**: the most trustworthy numeric results in this repo today are
  still the training-side metrics (`eval_loss`, token accuracy, entropy). The
  holdout examples are useful qualitative evidence, but they should not be read
  as a rigorous correctness benchmark.

---

## Model Architecture

- **Base Model**: Qwen3-0.6B (600M parameter language model)
- **Training Method**: QLoRA (4-bit quantization + LoRA adapters)
- **Adapters**: LoRA rank=32, alpha=64 on QKV projections
- **Training Data**: 967 contrastive records (120-record coverage pool for Optuna)
- **Output Format**: Plaintext triplet sections [ENTAILED] + [NON-ENTAILED] + [CONCLUSION]

### Why Contrastive Learning?

By including false premises [Candidate NOT_ENTAILED] in the **input**, the model learns:
- ✅ Which premises are true (entailed)
- ✅ Which premises are false (non-entailed)
- ✅ How to reason about the distinction
- ✅ When to accept vs. reject logical claims

This teaches **negative inference** — a critical reasoning capability beyond positive-only examples.

---

## Optuna Hyperparameter Search

### Search Configuration

- **Coverage Pool**: 120 records (5% of data)
- **Trials**: 7 total
- **Objective**: Minimize eval_loss
- **Best Trial**: Trial 3 with eval_loss 1.1910

### Trial Results

| Trial | Params | Eval Loss | Status |
|-------|--------|-----------|--------|
| 0 | lr_scheduler=cosine | Failed | Text encoding error |
| 1 | - | (not shown) | - |
| 2 | lora_r=16, alpha=16 | 1.9330 | |
| 3 | lora_r=32, alpha=64 | **1.1910** | **Best** ✓ |
| 4 | lora_r=32, alpha=32 | 1.6864 | |
| 5 | lora_r=16, alpha=64 | 1.2844 | |
| 6 | lora_r=16, alpha=16 | 1.6336 | |

---

## Contrastive Dataset Transformation

### Pipeline: `src/reformat_contrastive.py`

**Input** (JSON from upstream):
```json
{
  "input_text": "Quote here",
  "output_text": {
    "entailed_triplets": [...],
    "non_entailed_triplets": [...],
    "conclusion_hypothesis": "..."
  }
}
```

**Output** (plaintext with contrastive context):
```json
{
  "input_text": "Quote here\n\n[Candidate NOT_ENTAILED]\nfalse_premise_1 | relation | object\nfalse_premise_2 | relation | object",
  "output_text": "[ENTAILED]\ntrue_premise | relation | object\n\n[NON-ENTAILED]\nfalse_premise | relation | object\n\n[CONCLUSION]\n..."
}
```

**Transformation**:
1. Parse JSON structured triplets from upstream
2. Extract NOT_ENTAILED triplets
3. Inject as [Candidate NOT_ENTAILED] into model input
4. Format output as plaintext sections
5. Generate JSONL ready for training

---

## Known Limitations & Next Steps

### Current Limitations

- ⚠️ **Output Format**: Model generates JSON instead of triplet plaintext (model/pretraining issue, not contrastive feature)
- ⚠️ **Data Scale**: 120-record coverage pool is minimal; recommend 500+ for production
- ⚠️ **Single Epoch**: Model trained for 1 epoch; recommend 3-5 epochs with patience-based early stopping
- ⚠️ **Benchmark Strength**: Current holdout validation proves contrastive injection and output behavior, but not semantic correctness against authoritative ground truth for the task
- ⚠️ **Reward Design**: Current SPO/RL path uses a heuristic format-oriented reward; it is useful for structure shaping, but it is not yet a robust semantic judge of answer quality

### Next Steps

1. **Full Dataset Training**: Scale from 120 to 967 records (all with contrastive context)
2. **Extended Epochs**: Train 3-5 epochs with eval-based patience
3. **Output Format Fix**: Implement constraint decoder or SPO/RL refinement for triplet format
4. **Ground-Truth Evaluation Suite**: Build a held-out benchmark with authoritative reference answers and score generated outputs against those references, not just format compliance
5. **Preference Refinement**: Add pairwise chosen/rejected or judge-scored follow-up alignment so the model learns to prefer the correct structured answer over malformed or semantically weak outputs
6. **Transfer Learning**: Fine-tune on downstream reasoning tasks (NLI, entailment, etc.)

---

## Files Reference

| File | Purpose |
|------|---------|
| `src/train_final.py` | End-to-end training orchestration |
| `src/infer_constrained.py` | Inference with format validation |
| `src/reformat_contrastive.py` | Transform JSON → plaintext with contrastive context |
| `src/config.py` | Centralized configuration |
| `data/train_contrastive_clean_967.jsonl` | Production training dataset |
| `output/best_params.json` | Optuna-tuned hyperparameters |
| `docs/HOLDOUT_VALIDATION_REPORT.md` | Full validation report with original ↔ inferred |
| `docs/DATASET_METADATA_TRACKING.md` | Dataset filtering & mapping explanation |

---

## Citation

If you use this pipeline, please cite:

```bibtex
@software{spo_reasoning_2026,
  title = {SPO Reasoning Model Pipeline: Semantic Premise Ordering with Contrastive Learning},
  author = {Josep Hua},
  year = {2026},
  url = {https://github.com/yourusername/spo-reasoning-model-pipeline}
}
```

---

## License

MIT License. See LICENSE file for details.

---

## Contact

For questions or issues, open a GitHub issue or contact the maintainer.

---

## Data Format Evolution

This project supports both plaintext and hybrid YAML/Markdown formats for training data.

### Plaintext Format (Original)
```
[ENTAILED]
premise | relation | object

[NON-ENTAILED]
false_premise | relation | object

[CONCLUSION]
...
```

### Hybrid YAML/Markdown Format (Recommended)
```
**Entailed Premises:**
  - premise | relation | object

**Non-Entailed Premises:**
  - false_premise | relation | object

**Conclusion:**
...
```

**Why hybrid format?**
- ✅ More readable for humans (Markdown structure)
- ✅ Better for LLMs (explicit headings, bullet lists)
- ✅ Token-efficient (2-3 lines per premise)
- ✅ Explicit N/A for empty sections (avoids hallucinations)
- ✅ Bidirectional translation available

### Format Translation

Use `src/format_translator.py` to convert between formats:

```python
from format_translator import plaintext_to_hybrid_yaml, hybrid_yaml_to_plaintext

# Plaintext → Hybrid
hybrid_record = plaintext_to_hybrid_yaml(input_text, output_text)

# Hybrid → Plaintext
plaintext_record = hybrid_yaml_to_plaintext(input_text, output_text)
```

Or use the batch transformation scripts:
- `src/reformat_contrastive.py` — Transform to plaintext format
- `src/reformat_contrastive_hybrid.py` — Transform to hybrid format

### Production Datasets

| File | Format | Records | Status |
|------|--------|---------|--------|
| `data/train_contrastive_clean_967.jsonl` | Plaintext triplets | 967 | Original |
| `data/train_contrastive_hybrid_clean_967.jsonl` | Hybrid YAML/Markdown | 967 | **Recommended** ✓ |

Both contain the same 967 records with contrastive NOT_ENTAILED context. Choose based on downstream model preferences.
