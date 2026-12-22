"""Canonical path configuration for the FER+ reproducibility repository.

Environment variables:
  FER_REPO_ROOT: optional path to the cloned Git repository.
  FER_DATA_DIR: required in normal use when FER+ data are stored externally;
                defaults to <repo>/datasets/FERPlus for local development.
"""
from __future__ import annotations
import os
from pathlib import Path


def get_repo_root(script_file: str | Path | None = None) -> Path:
    explicit = os.environ.get("FER_REPO_ROOT", "").strip()
    if explicit:
        root = Path(explicit).expanduser().resolve()
    elif script_file is not None:
        here = Path(script_file).expanduser().resolve().parent
        root = here.parent if here.name.lower() == "src" else here
    else:
        root = Path.cwd().resolve()
    return root


def get_data_root(script_file: str | Path | None = None) -> Path:
    explicit = os.environ.get("FER_DATA_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    return get_repo_root(script_file) / "datasets" / "FERPlus"


def get_feature_dir(script_file: str | Path | None = None) -> Path:
    return get_data_root(script_file) / "features"


def get_results_dir(script_file: str | Path | None = None) -> Path:
    return get_data_root(script_file) / "results"
