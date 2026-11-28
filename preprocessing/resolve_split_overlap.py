
import hashlib
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLITS = {
    "DiverseVul": {
        "train": BASE_DIR / "data/splits/cpp/train.csv",
        "validation": BASE_DIR / "data/splits/cpp/validation.csv",
    },
    "PyCode-Vul": {
        "train": BASE_DIR / "data/splits/python/train.csv",
        "validation": BASE_DIR / "data/splits/python/validation.csv",
    },
}

AUDIT_DIR = BASE_DIR / "data/audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_PATH = AUDIT_DIR / "split_overlap_resolution_report.json"


# ============================================================
# FINGERPRINT
# ============================================================

def normalized_code_hash(code):
    normalized = " ".join(str(code).split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# ============================================================
# RESOLVE OVERLAP
# ============================================================

def resolve_overlap(dataset_name, train_path, validation_path):

    print("\n" + "=" * 65)
    print(f"RESOLVING OVERLAP: {dataset_name}")
    print("=" * 65)

    if not train_path.exists():
        raise FileNotFoundError(train_path)

    if not validation_path.exists():
        raise FileNotFoundError(validation_path)

    train_df = pd.read_csv(train_path)
    validation_df = pd.read_csv(validation_path)

    for name, df in [
        ("training", train_df),
        ("validation", validation_df),
    ]:
        required = {"code", "label", "repository"}

        missing = required.difference(df.columns)

        if missing:
            raise ValueError(
                f"{dataset_name} {name} is missing columns: "
                f"{sorted(missing)}"
            )

        if df["code"].isna().any():
            raise ValueError(
                f"{dataset_name} {name} contains missing code."
            )

    # Fingerprints of validation code.
    validation_hashes = validation_df["code"].apply(
        normalized_code_hash
    )

    validation_hash_set = set(validation_hashes)

    # Identify training rows matching validation code.
    train_hashes = train_df["code"].apply(
        normalized_code_hash
    )

    overlap_mask = train_hashes.isin(
        validation_hash_set
    )

    removed_rows = train_df.loc[overlap_mask].copy()

    # Preserve validation data; filter training only.
    cleaned_train = train_df.loc[
        ~overlap_mask
    ].copy()

    # Check that both labels remain.
    remaining_labels = set(
        pd.to_numeric(
            cleaned_train["label"],
            errors="coerce"
        ).dropna().astype(int).unique()
    )

    if remaining_labels != {0, 1}:
        raise RuntimeError(
            f"{dataset_name}: Filtering removed a class. "
            "Manual review is required."
        )

    # Check repository separation.
    train_repositories = set(
        cleaned_train["repository"].astype(str)
    )

    validation_repositories = set(
        validation_df["repository"].astype(str)
    )

    repository_overlap = (
        train_repositories.intersection(
            validation_repositories
        )
    )

    if repository_overlap:
        raise RuntimeError(
            f"{dataset_name}: Repository overlap remains."
        )

    # Check normalized code separation.
    remaining_train_hashes = set(
        cleaned_train["code"].apply(normalized_code_hash)
    )

    remaining_validation_hashes = set(
        validation_df["code"].apply(normalized_code_hash)
    )

    remaining_code_overlap = (
        remaining_train_hashes.intersection(
            remaining_validation_hashes
        )
    )

    if remaining_code_overlap:
        raise RuntimeError(
            f"{dataset_name}: Normalized code overlap remains."
        )

    # Save only after checks pass.
    cleaned_train.to_csv(
        train_path,
        index=False,
        encoding="utf-8"
    )

    result = {
        "dataset": dataset_name,
        "original_training_records": int(len(train_df)),
        "validation_records_unchanged": int(len(validation_df)),
        "training_rows_removed": int(overlap_mask.sum()),
        "remaining_training_records": int(len(cleaned_train)),
        "remaining_training_labels": {
            str(label): int(count)
            for label, count in (
                cleaned_train["label"]
                .value_counts()
                .sort_index()
                .items()
            )
        },
        "repository_overlap_after_filtering": len(
            repository_overlap
        ),
        "normalized_code_overlap_after_filtering": len(
            remaining_code_overlap
        ),
        "status": "PASS",
    }

    print("Original training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Training rows removed:", int(overlap_mask.sum()))
    print("Remaining training records:", len(cleaned_train))
    print("Repository overlap:", len(repository_overlap))
    print("Normalized code overlap:", len(remaining_code_overlap))
    print("Status: PASS")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - SPLIT OVERLAP RESOLUTION")
    print("=" * 65)

    results = []

    for dataset_name, paths in SPLITS.items():

        result = resolve_overlap(
            dataset_name,
            paths["train"],
            paths["validation"]
        )

        results.append(result)

    report = {
        "project": "IntelliReview",
        "purpose": (
            "Remove normalized source-code overlap between "
            "training and validation partitions."
        ),
        "policy": (
            "Validation files are preserved. Matching "
            "training rows are excluded."
        ),
        "datasets": results,
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("OVERLAP RESOLUTION COMPLETED")
    print("=" * 65)

    print("Report:", REPORT_PATH)


if __name__ == "__main__":
    main()
