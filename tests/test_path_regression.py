"""Fast regression checks for the repository/data path contract (no FER+ data required)."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fer_paths import get_repo_root, get_data_root, get_feature_dir, get_results_dir


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "repo clone"
        data = Path(td) / "external FERPlus"
        (root / "src").mkdir(parents=True)
        data.mkdir()
        script = root / "src" / "example.py"
        old_repo, old_data = os.environ.get("FER_REPO_ROOT"), os.environ.get("FER_DATA_DIR")
        try:
            os.environ["FER_REPO_ROOT"] = str(root)
            os.environ["FER_DATA_DIR"] = str(data)
            assert get_repo_root(script) == root.resolve()
            assert get_data_root(script) == data.resolve()
            assert get_feature_dir(script) == data.resolve() / "features"
            assert get_results_dir(script) == data.resolve() / "results"
            del os.environ["FER_REPO_ROOT"]
            del os.environ["FER_DATA_DIR"]
            assert get_repo_root(script) == root.resolve()
            assert get_data_root(script) == (root / "datasets" / "FERPlus").resolve()
        finally:
            if old_repo is None: os.environ.pop("FER_REPO_ROOT", None)
            else: os.environ["FER_REPO_ROOT"] = old_repo
            if old_data is None: os.environ.pop("FER_DATA_DIR", None)
            else: os.environ["FER_DATA_DIR"] = old_data
    print("PASS: explicit FER_REPO_ROOT and FER_DATA_DIR resolution")
    print("PASS: default <repo>/datasets/FERPlus fallback")
    print("PASS: feature/results directories remain under external FER+ data root")


if __name__ == "__main__":
    main()
