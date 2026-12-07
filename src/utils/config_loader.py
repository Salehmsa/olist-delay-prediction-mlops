import copy
import os
from pathlib import Path

import yaml

_CONFIG_FILE = Path(__file__).parents[2] / "config" / "config.yaml"
_cache = {"mtime": None, "config": None}


def _read_config() -> dict:
    """
    Parse config.yaml once and re-parse only when the file changes (mtime).
    Dec 2026: the load test showed load_config() being called on every
    prediction (prediction log, drift report) and YAML parsing costing more
    than the model itself. Callers get a deep copy, so mutating the result
    can never leak into the next caller.
    """
    mtime = _CONFIG_FILE.stat().st_mtime_ns
    if _cache["mtime"] != mtime:
        with open(_CONFIG_FILE, "r", encoding="utf-8") as file:
            _cache["config"] = yaml.safe_load(file)
        _cache["mtime"] = mtime
    return copy.deepcopy(_cache["config"])


def load_config():

    config = _read_config()

    # Section 8: the one setting that legitimately differs between "running
    # on your laptop" (config.yaml's local sqlite:///mlflow.db) and "running
    # in a container" (docker-compose's own mlflow service, reached over the
    # network at http://mlflow:5000, its data in a Docker-managed volume -
    # not a path on this laptop). Everything else in config.yaml stays the
    # same in both places, so only this one value gets an override, and only
    # when it's actually set - unset locally, so local behavior is unchanged.
    tracking_uri_override = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri_override:
        config["mlflow"]["tracking_uri"] = tracking_uri_override

    return config
