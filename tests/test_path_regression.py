
"""Pytest regression checks for the repository/data path contract."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fer_paths import (
    get_repo_root,
    get_data_root,
    get_feature_dir,
    get_results_dir,
)


def create_test_structure(base: Path):
    root = base / "repo clone"
    data = base / "external FERPlus"

    (root / "src").mkdir(parents=True)
    data.mkdir()

    script = root / "src" / "example.py"
    return root, data, script


def test_explicit_environment_paths():
    with tempfile.TemporaryDirectory() as td:
        root, data, script = create_test_structure(Path(td))

        old_repo = os.environ.get("FER_REPO_ROOT")
        old_data = os.environ.get("FER_DATA_DIR")

        try:
            os.environ["FER_REPO_ROOT"] = str(root)
            os.environ["FER_DATA_DIR"] = str(data)

            assert get_repo_root(script) == root.resolve()
            assert get_data_root(script) == data.resolve()
            assert get_feature_dir(script) == data.resolve() / "features"
            assert get_results_dir(script) == data.resolve() / "results"

        finally:
            if old_repo is None:
                os.environ.pop("FER_REPO_ROOT", None)
            else:
                os.environ["FER_REPO_ROOT"] = old_repo

            if old_data is None:
                os.environ.pop("FER_DATA_DIR", None)
            else:
                os.environ["FER_DATA_DIR"] = old_data


def test_default_dataset_fallback():
    with tempfile.TemporaryDirectory() as td:
        root, data, script = create_test_structure(Path(td))

        old_repo = os.environ.get("FER_REPO_ROOT")
        old_data = os.environ.get("FER_DATA_DIR")

        try:
            os.environ["FER_REPO_ROOT"] = str(root)
            os.environ.pop("FER_DATA_DIR", None)

            assert get_repo_root(script) == root.resolve()
            assert get_data_root(script) == (
                root / "datasets" / "FERPlus"
            ).resolve()

        finally:
            if old_repo is None:
                os.environ.pop("FER_REPO_ROOT", None)
            else:
                os.environ["FER_REPO_ROOT"] = old_repo

            if old_data is None:
                os.environ.pop("FER_DATA_DIR", None)
            else:
                os.environ["FER_DATA_DIR"] = old_data


def test_feature_and_results_directories():
    with tempfile.TemporaryDirectory() as td:
        root, data, script = create_test_structure(Path(td))

        old_repo = os.environ.get("FER_REPO_ROOT")
        old_data = os.environ.get("FER_DATA_DIR")

        try:
            os.environ["FER_REPO_ROOT"] = str(root)
            os.environ["FER_DATA_DIR"] = str(data)

            assert get_feature_dir(script).parent == data.resolve()
            assert get_results_dir(script).parent == data.resolve()

        finally:
            if old_repo is None:
                os.environ.pop("FER_REPO_ROOT", None)
            else:
                os.environ["FER_REPO_ROOT"] = old_repo

            if old_data is None:
                os.environ.pop("FER_DATA_DIR", None)
            else:
                os.environ["FER_DATA_DIR"] = old_data
