from pathlib import Path
import sys
import pandas as pd

from fer_paths import get_data_root

DATA_ROOT = get_data_root(__file__)
FILES = {
    "train": DATA_ROOT / "train_metadata.csv",
    "validation": DATA_ROOT / "validation_metadata.csv",
    "test": DATA_ROOT / "test_metadata.csv",
}
EXPECTED_COUNTS = {"train": 26040, "validation": 3316, "test": 3285}


def main():
    print("=" * 72)
    print("FER+ CROSS-SPLIT FILENAME LEAKAGE CHECK (STRICT)")
    print("=" * 72)
    dfs = {}
    all_ok = True

    for split, path in FILES.items():
        if not path.is_file():
            print(f"ERROR: Missing metadata file: {path}")
            all_ok = False
            continue
        try:
            df = pd.read_csv(path)
            missing = {"image_name", "label"} - set(df.columns)
            if missing:
                raise ValueError(f"missing required columns: {sorted(missing)}")
            names = df["image_name"].astype("string").fillna("").str.strip()
            if (names == "").any():
                raise ValueError(f"{int((names == '').sum())} blank image_name value(s)")
            if len(df) != EXPECTED_COUNTS[split]:
                raise ValueError(f"expected {EXPECTED_COUNTS[split]} rows, found {len(df)}")
            duplicate_mask = names.duplicated(keep=False)
            if duplicate_mask.any():
                print(f"ERROR: {split} contains {int(duplicate_mask.sum())} rows with duplicate filenames.")
                print(names[duplicate_mask].head(20).to_string(index=False))
                all_ok = False
            labels = pd.to_numeric(df["label"], errors="coerce")
            if labels.isna().any() or not labels.isin(range(8)).all():
                raise ValueError("labels must be numeric FER+ class IDs 0..7")
            df = df.copy()
            df["_normalized_name"] = names.str.casefold()
            dfs[split] = df
            print(f"{split:12s}: {len(df):6d} rows | {names.nunique():6d} unique filenames | " + ("PASS" if not duplicate_mask.any() else "FAIL"))
        except Exception as exc:
            print(f"ERROR: {split}: {exc}")
            all_ok = False

    if len(dfs) == len(FILES):
        print("\n" + "=" * 72 + "\nPAIRWISE CROSS-SPLIT OVERLAP\n" + "=" * 72)
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            names_a = set(dfs[a]["_normalized_name"])
            names_b = set(dfs[b]["_normalized_name"])
            overlap = sorted(names_a.intersection(names_b))
            print(f"{a} vs {b}: {len(overlap)} overlapping filename(s)")
            if overlap:
                all_ok = False
                print("First overlapping filenames (case-insensitive comparison):")
                for name in overlap[:20]:
                    print("  ", name)

        combined = pd.concat(
            [dfs[s][["_normalized_name"]].assign(split=s) for s in FILES],
            ignore_index=True,
        )
        dup = combined[combined["_normalized_name"].duplicated(keep=False)]
        print("\nGLOBAL CHECK")
        print("Total metadata rows :", len(combined))
        print("Unique normalized names:", combined["_normalized_name"].nunique())
        print("Rows participating in duplicates:", len(dup))
        if not dup.empty:
            all_ok = False
            print(dup.sort_values("_normalized_name").head(60).to_string(index=False))
    else:
        all_ok = False
        print("\nPairwise comparison skipped because one or more split files could not be loaded.")

    print("\n" + "=" * 72)
    print("RESULT: PASS" if all_ok else "RESULT: FAIL")
    if all_ok:
        print("No duplicate filenames within or across the three splits.")
        print("Note: filename checks cannot detect identical image content saved under different filenames.")
    else:
        print("Resolve the reported metadata/count/duplicate issue before claiming split integrity.")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
