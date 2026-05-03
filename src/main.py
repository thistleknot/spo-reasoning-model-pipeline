from pathlib import Path
import argparse
import os
import sys

import mlflow

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.config as config
from src.search import run_search
from src.train_final import run_final_training


def setup_mlflow() -> None:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qwen3-0.6B QLoRA Fine-Tuning Pipeline")
    parser.add_argument(
        "--force-search",
        action="store_true",
        help="Run the sample Optuna search even if best_params.json already exists.",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Skip Optuna and train immediately. Fails if best_params.json is missing.",
    )
    parser.add_argument(
        "--skip-filter",
        action="store_true",
        help="Disable length filtering (useful for structured/longer outputs like semantic triplets).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.force_search and args.force_train:
        print("[ERROR] Choose only one of --force-search or --force-train.")
        return 1

    setup_mlflow()
    best_params_exists = os.path.exists(config.BEST_PARAMS_PATH)

    try:
        if args.force_search:
            print("[INFO] --force-search provided. Running sample-only Optuna search.")
            run_search(force_search=True)
            print(f"[SUCCESS] Search phase wrote {config.BEST_PARAMS_PATH}.")
            return 0

        if args.force_train:
            if not best_params_exists:
                print("[ERROR] best_params.json is missing. Cannot run --force-train.")
                return 1
            print("[INFO] --force-train provided. Skipping Optuna search.")
            run_final_training(best_params_path=config.BEST_PARAMS_PATH, skip_filter=args.skip_filter)
            print(f"[SUCCESS] Full training completed at {config.BEST_ADAPTER_DIR}.")
            return 0

        if best_params_exists:
            print("[INFO] best_params.json found. Skipping Optuna and starting full training.")
            run_final_training(best_params_path=config.BEST_PARAMS_PATH, skip_filter=args.skip_filter)
            print(f"[SUCCESS] Full training completed at {config.BEST_ADAPTER_DIR}.")
            return 0

        print("[INFO] No best_params.json found. Running sample-only Optuna search.")
        run_search(force_search=False)
        print("[INFO] Search phase complete. Run python src/main.py again for full training.")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
