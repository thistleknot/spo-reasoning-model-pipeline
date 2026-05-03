import json
import os
from typing import Any, Dict

import mlflow
import optuna

import src.config as config
from src.data import load_dataset, split_dataset
from src.objective import optuna_objective


def _current_best_params_metadata() -> Dict[str, Any]:
    return {
        "sampling_policy_tag": config.SAMPLING_POLICY_TAG,
        "study_name": config.STUDY_NAME,
        "coverage_pool_size": config.COVERAGE_POOL_SIZE,
        "coverage_rounds": config.COVERAGE_ROUNDS,
        "token_target": config.TOKEN_TARGET,
        "max_seq_length": config.MAX_SEQ_LENGTH,
    }


def _saved_best_params_are_current() -> bool:
    if not os.path.exists(config.BEST_PARAMS_PATH) or not os.path.exists(config.BEST_PARAMS_METADATA_PATH):
        return False

    with open(config.BEST_PARAMS_METADATA_PATH, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return metadata == _current_best_params_metadata()


def _save_best_params(best_params: Dict[str, Any]) -> Dict[str, Any]:
    with open(config.BEST_PARAMS_PATH, "w", encoding="utf-8") as handle:
        json.dump(best_params, handle, indent=2)
    with open(config.BEST_PARAMS_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(_current_best_params_metadata(), handle, indent=2)
    return best_params


def _completed_trial_count(study: optuna.Study) -> int:
    return len(
        [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    )


def run_search(
    max_trials_total: int = config.MAX_TRIALS_TOTAL,
    force_search: bool = False,
) -> Dict[str, Any]:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    if _saved_best_params_are_current() and not force_search:
        with open(config.BEST_PARAMS_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)

    dataset = load_dataset(config.DATASET_PATH)
    train_ds, eval_ds = split_dataset(
        dataset,
        eval_fraction=config.EVAL_FRACTION,
        seed=config.SEED,
    )

    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment("qwen3-qlora")

    study = optuna.create_study(
        study_name=config.STUDY_NAME,
        storage=f"sqlite:///{config.STUDY_DB_PATH}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
        load_if_exists=True,
    )
    completed_trials = _completed_trial_count(study)
    remaining_trials = max(0, max_trials_total - completed_trials)

    if remaining_trials == 0:
        if completed_trials == 0:
            raise RuntimeError("Optuna study exists but has no completed trials.")
        return _save_best_params(dict(study.best_trial.params))

    with mlflow.start_run(run_name=config.STUDY_NAME):
        def objective(trial: optuna.Trial) -> float:
            with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
                eval_loss = optuna_objective(
                    trial=trial,
                    model_id=config.MODEL_ID,
                    tokenizer=None,
                    train_ds=train_ds,
                    eval_ds=eval_ds,
                )
                for key, value in trial.params.items():
                    mlflow.log_param(key, value)
                mlflow.log_param("sampling_policy_tag", config.SAMPLING_POLICY_TAG)
                mlflow.log_metric("eval_loss", eval_loss)
                return eval_loss

        study.optimize(objective, n_trials=remaining_trials, show_progress_bar=False)

        best_params = dict(study.best_trial.params)
        mlflow.log_metric("best_eval_loss", float(study.best_value))
        mlflow.log_param("completed_trials", _completed_trial_count(study))
        mlflow.log_param("sampling_policy_tag", config.SAMPLING_POLICY_TAG)

    _save_best_params(best_params)
    print(
        f"study={config.STUDY_NAME} best_value={study.best_value} "
        f"completed_trials={_completed_trial_count(study)} remaining_trials="
        f"{max(0, max_trials_total - _completed_trial_count(study))}"
    )
    print(f"best_params={best_params}")
    return best_params


def run_cascade(
    max_trials_total: int = config.MAX_TRIALS_TOTAL,
    force_search: bool = False,
) -> Dict[str, Any]:
    return run_search(max_trials_total=max_trials_total, force_search=force_search)
