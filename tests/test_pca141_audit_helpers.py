"""Unit tests for the PCA-141 evidence-audit helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from audit_pca141_evidence import close, load_csv


def test_close_uses_absolute_tolerance():
    assert close(0.700000, 0.700004)
    assert not close(0.700000, 0.700006)


def test_load_csv_reads_seed_variant_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text(
        "seed,variant,test_accuracy\n42,A1,0.77\n123,A2,0.78\n",
        encoding="utf-8",
    )

    rows = load_csv(path)

    assert rows[(42, "A1")]["test_accuracy"] == "0.77"
    assert rows[(123, "A2")]["test_accuracy"] == "0.78"


def test_load_csv_rejects_duplicate_seed_variant_rows(tmp_path):
    path = tmp_path / "metrics.csv"
    path.write_text(
        "seed,variant,test_accuracy\n42,A1,0.77\n42,A1,0.78\n",
        encoding="utf-8",
    )

    with pytest.raises(AssertionError, match="Duplicate CSV row"):
        load_csv(path)
