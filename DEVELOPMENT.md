# Development Setup

## Quick Start

```bash
# Clone the repository
git clone https://github.com/yourusername/spo-reasoning-model-pipeline.git
cd spo-reasoning-model-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# Install dev dependencies (optional)
pip install -e ".[dev]"
```

## Installing from Requirements

```bash
pip install -r requirements.txt
```

## Training the Model

```bash
cd src
python train_final.py \
  --data_path ../data/train_contrastive_clean_967.jsonl \
  --model_id Qwen/Qwen3-0.6B \
  --output_dir ../output/model \
  --num_epochs 3
```

## Running Inference

```bash
python infer_constrained.py \
  --quote "Your quote here" \
  --model_dir ../output/model
```

## Running Optuna Hyperparameter Search

```bash
python search.py \
  --data_path ../data/train_contrastive_clean_967.jsonl \
  --num_trials 10
```

## Code Quality

```bash
# Format code
black src/

# Lint
ruff check src/

# Type checking
mypy src/
```

## Testing

```bash
pytest tests/
pytest -v tests/test_data.py
```

## Project Structure

- `src/` — All source code (training, inference, data, etc.)
- `data/` — Training datasets
- `output/` — Model checkpoints, best params, results
- `docs/` — Documentation, validation reports, examples
- `tests/` — Unit tests (to be added)

## Key Files

| File | Purpose |
|------|---------|
| `src/train_final.py` | End-to-end training orchestration |
| `src/infer_constrained.py` | Inference with format validation |
| `src/reformat_contrastive.py` | Dataset transformation pipeline |
| `data/train_contrastive_clean_967.jsonl` | Production training dataset |
| `output/best_params.json` | Optuna-tuned hyperparameters |

## Documentation

- `README.md` — Project overview, quick start, architecture
- `docs/HOLDOUT_VALIDATION_REPORT.md` — Training results, holdout validation
- `docs/DATASET_METADATA_TRACKING.md` — Dataset filtering, mapping, statistics
- `docs/DATASET_SAMPLES.yaml` — 3 training examples in YAML format
- `docs/QUICKSTART_TRACKING.md` — Quick reference for holdout quotes

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes and add tests
4. Format with `black` and lint with `ruff`
5. Commit with descriptive messages
6. Push and create a Pull Request

## License

MIT License. See LICENSE file for details.
