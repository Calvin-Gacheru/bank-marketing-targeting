"""Experiment tracking with MLflow.

Every training run logs its parameters, metrics, figures and model. The production model is
registered in the MLflow Model Registry with an auto-incremented version.

    mlflow ui --backend-store-uri sqlite:///mlflow.db      # browse runs at http://localhost:5000

Tracking is optional: if MLflow isn't installed (e.g. in the slim serving image) or
MLFLOW_DISABLE=1 is set, training still works and this module does nothing.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def log_run(experiment: str, run_name: str, params: dict, metrics: dict,
            artifacts: list[str | Path] = (), sk_model=None, registered_name: str | None = None,
            tags: dict | None = None) -> str | None:
    """Log one run. Returns the MLflow run id, or None when tracking is disabled."""
    if os.getenv("MLFLOW_DISABLE") == "1":
        return None
    try:
        import mlflow
    except ImportError:
        print("[tracking] mlflow not installed; skipping (pip install -e '.[mlops]')")
        return None
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    try:
        return _log(mlflow, experiment, run_name, params, metrics, artifacts, sk_model,
                    registered_name, tags)
    except Exception as e:  # tracking must never break training
        print(f"[tracking] WARNING: MLflow logging failed ({type(e).__name__}: {e})")
        return None


def _log(mlflow, experiment, run_name, params, metrics, artifacts, sk_model, registered_name,
         tags):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        flat_params = {k: (json.dumps(v) if isinstance(v, list | tuple) else v)
                       for k, v in _flatten(params).items()}
        mlflow.log_params({k: str(v)[:500] for k, v in flat_params.items()})
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in _flatten(metrics).items()
                            if isinstance(v, int | float) and not isinstance(v, bool)})
        mlflow.set_tags({"git_commit": _git_commit() or "unknown", **(tags or {})})
        for a in artifacts:
            if Path(a).exists():
                mlflow.log_artifact(str(a))
        if sk_model is not None:
            import mlflow.sklearn
            # cloudpickle: the pipelines contain LightGBM / custom objects that MLflow's
            # default skops format refuses to load without an explicit allow-list.
            mlflow.sklearn.log_model(sk_model, name="model", serialization_format="cloudpickle",
                                     registered_model_name=registered_name)
        print(f"[tracking] MLflow run {run.info.run_id} logged to experiment '{experiment}'")
        return run.info.run_id
