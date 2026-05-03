import os


def _get_env(name: str, default: str) -> str:
    return os.environ.get(name, default)


MODEL_ID = _get_env("MODEL_ID", "Qwen/Qwen3-0.6B")
DATASET_PATH = _get_env("DATASET_PATH", "/tmp/triplet-abductive-native-full-20250501/output/train.jsonl")

OUTPUT_DIR = _get_env("OUTPUT_DIR", "output")
SAMPLING_POLICY_TAG = _get_env("SAMPLING_POLICY_TAG", "coverage-pool120-boxcox-no-replacement")
BEST_ADAPTER_DIR = _get_env("BEST_ADAPTER_DIR", os.path.join(OUTPUT_DIR, "best_adapter"))
BEST_PARAMS_PATH = _get_env("BEST_PARAMS_PATH", os.path.join(OUTPUT_DIR, "best_params.json"))
BEST_PARAMS_METADATA_PATH = _get_env(
    "BEST_PARAMS_METADATA_PATH",
    os.path.join(OUTPUT_DIR, "best_params_metadata.json"),
)
STUDY_DB_PATH = _get_env("STUDY_DB_PATH", os.path.join(OUTPUT_DIR, "optuna_studies.db"))
MLFLOW_TRACKING_URI = _get_env("MLFLOW_TRACKING_URI", os.path.join(OUTPUT_DIR, "mlflow"))

STUDY_NAME = _get_env("STUDY_NAME", f"qlora-{SAMPLING_POLICY_TAG}-search")
MAX_TRIALS_TOTAL = int(_get_env("MAX_TRIALS_TOTAL", "5"))
EVAL_FRACTION = float(_get_env("EVAL_FRACTION", "0.1"))
COVERAGE_POOL_SIZE = int(_get_env("COVERAGE_POOL_SIZE", "120"))
COVERAGE_ROUNDS = int(_get_env("COVERAGE_ROUNDS", "3"))
EVAL_POOL_SIZE = int(_get_env("EVAL_POOL_SIZE", "60"))

MAX_SEQ_LENGTH = int(_get_env("MAX_SEQ_LENGTH", "512"))
PER_DEVICE_BATCH_SIZE = int(_get_env("PER_DEVICE_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(_get_env("GRADIENT_ACCUMULATION_STEPS", "4"))
TOKEN_TARGET = int(
    _get_env("TOKEN_TARGET", str(MAX_SEQ_LENGTH * PER_DEVICE_BATCH_SIZE))
)
LENGTH_PARTITIONS = int(_get_env("LENGTH_PARTITIONS", "4"))
LENGTH_MAD_RANGE = float(_get_env("LENGTH_MAD_RANGE", "2.0"))
SEED = int(_get_env("SEED", "42"))

# ===== Inference Config =====
INFERENCE_INPUT_PATH = _get_env("INFERENCE_INPUT_PATH", "/tmp/holdout_test_inputs.jsonl")
INFERENCE_OUTPUT_PATH = _get_env("INFERENCE_OUTPUT_PATH", "output/inference_results.json")
INFERENCE_TEMPERATURE = float(_get_env("INFERENCE_TEMPERATURE", "0.3"))
INFERENCE_MAX_LENGTH = int(_get_env("INFERENCE_MAX_LENGTH", "512"))
INFERENCE_TOP_P = float(_get_env("INFERENCE_TOP_P", "0.9"))

TARGET_MODULES_MAP = {
    "qkv": ["q_proj", "k_proj", "v_proj"],
    "qkvo": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "all_linear": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}
