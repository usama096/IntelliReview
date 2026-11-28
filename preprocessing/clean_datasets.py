
import hashlib
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CPP_INPUT = (
    BASE_DIR
    / "data/processed/cpp/diversevul_normalized.csv"
)

PYTHON_TRAIN_INPUT = (
    BASE_DIR
    / "data/processed/python/pycode_vul_train_normalized.csv"
)

PYTHON_TEST_INPUT = (
    BASE_DIR
    / "data/processed/python/pycode_vul_test_normalized.csv"
)

CPP_OUTPUT_DIR = BASE_DIR / "data/processed/cpp"
PYTHON_OUTPUT_DIR = BASE_DIR / "data/processed/python"
AUDIT_DIR = BASE_DIR / "data/audit"

for directory in [
    CPP_OUTPUT_DIR,
    PYTHON_OUTPUT_DIR,
    AUDIT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# FINGERPRINT FUNCTIONS
# ============================================================

def exact_fingerprint(code):
    code = str(code)

    return hashlib.sha256(
        code.encode("utf-8")
    ).hexdigest()


def normalized_fingerprint(code):
    code = " ".join(str(code).split())

    return hashlib.sha256(
        code.encode("utf-8")
    ).hexdigest()


# ============================================================
# DATASET CLEANING
# ============================================================

def clean_dataset(df, dataset_name, quarantine_conflicts=False):
    """
    Clean exact duplicate code records.

    If quarantine_conflicts=True, all records belonging to
    exact-code groups with conflicting labels are quarantined.

    Original rows are never modified.
    """

    print("\n" + "=" * 65)
    print(f"CLEANING: {dataset_name}")
    print("=" * 65)

    df = df.copy().reset_index(drop=True)

    original_count = len(df)

    # Generate fingerprints.
    df["_exact_hash"] = df["code"].apply(
        exact_fingerprint
    )

    df["_normalized_hash"] = df["code"].apply(
        normalized_fingerprint
    )

    # --------------------------------------------------------
    # 1. FIND CONFLICTING LABEL GROUPS
    # --------------------------------------------------------

    label_counts = (
        df.groupby("_exact_hash")["label"]
        .nunique()
    )

    conflicting_hashes = set(
        label_counts[label_counts > 1].index
    )

    if quarantine_conflicts:

        quarantine_mask = (
            df["_exact_hash"].isin(conflicting_hashes)
        )

        quarantine_df = df.loc[
            quarantine_mask
        ].copy()

        working_df = df.loc[
            ~quarantine_mask
        ].copy()

    else:

        quarantine_df = df.iloc[0:0].copy()
        working_df = df.copy()

    # --------------------------------------------------------
    # 2. REMOVE EXACT DUPLICATES
    # --------------------------------------------------------

    before_deduplication = len(working_df)

    working_df = working_df.drop_duplicates(
        subset=["_exact_hash"],
        keep="first"
    )

    exact_duplicates_removed = (
        before_deduplication - len(working_df)
    )

    # --------------------------------------------------------
    # 3. COUNT NORMALIZED DUPLICATES
    # --------------------------------------------------------

    normalized_duplicate_count = int(
        working_df["_normalized_hash"]
        .duplicated()
        .sum()
    )

    # --------------------------------------------------------
    # 4. REMOVE INTERNAL HELPER COLUMNS
    # --------------------------------------------------------

    working_df = working_df.drop(
        columns=[
            "_exact_hash",
            "_normalized_hash",
        ]
    )

    quarantine_df = quarantine_df.drop(
        columns=[
            "_exact_hash",
            "_normalized_hash",
        ]
    )

    working_df = working_df.reset_index(drop=True)
    quarantine_df = quarantine_df.reset_index(drop=True)

    report = {
        "dataset": dataset_name,
        "original_records": int(original_count),
        "conflicting_code_groups": int(
            len(conflicting_hashes)
        ),
        "quarantined_records": int(
            len(quarantine_df)
        ),
        "exact_duplicates_removed": int(
            exact_duplicates_removed
        ),
        "remaining_records": int(
            len(working_df)
        ),
        "remaining_normalized_duplicate_records": (
            normalized_duplicate_count
        ),
        "automatic_label_changes": 0,
    }

    print("Original records:", original_count)
    print(
        "Conflicting code groups:",
        len(conflicting_hashes)
    )
    print(
        "Quarantined records:",
        len(quarantine_df)
    )
    print(
        "Exact duplicates removed:",
        exact_duplicates_removed
    )
    print(
        "Remaining records:",
        len(working_df)
    )
    print(
        "Remaining normalized duplicates:",
        normalized_duplicate_count
    )

    return working_df, quarantine_df, report


# ============================================================
# SAVE OUTPUTS
# ============================================================

def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print("\nSaved:", path)
    print("Records:", len(df))


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - STEP 4.6")
    print("CONSERVATIVE DATASET CLEANING")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    cpp_df = pd.read_csv(CPP_INPUT)

    train_df = pd.read_csv(PYTHON_TRAIN_INPUT)

    test_df = pd.read_csv(PYTHON_TEST_INPUT)

    # --------------------------------------------------------
    # CLEAN DIVERSEVUL
    # --------------------------------------------------------

    cpp_clean, cpp_quarantine, cpp_report = clean_dataset(
        cpp_df,
        "DiverseVul",
        quarantine_conflicts=True
    )

    save_csv(
        cpp_clean,
        CPP_OUTPUT_DIR / "diversevul_cleaned.csv"
    )

    save_csv(
        cpp_quarantine,
        AUDIT_DIR / "diversevul_label_conflicts_quarantine.csv"
    )

    # --------------------------------------------------------
    # CLEAN PYCODE-VUL TRAINING
    # --------------------------------------------------------

    train_clean, train_quarantine, train_report = clean_dataset(
        train_df,
        "PyCode-Vul Training",
        quarantine_conflicts=True
    )

    save_csv(
        train_clean,
        PYTHON_OUTPUT_DIR / "pycode_vul_train_cleaned.csv"
    )

    save_csv(
        train_quarantine,
        AUDIT_DIR / "pycode_vul_train_conflicts_quarantine.csv"
    )

    # --------------------------------------------------------
    # CLEAN PYCODE-VUL TESTING
    # --------------------------------------------------------

    test_clean, test_quarantine, test_report = clean_dataset(
        test_df,
        "PyCode-Vul Testing",
        quarantine_conflicts=True
    )

    save_csv(
        test_clean,
        PYTHON_OUTPUT_DIR / "pycode_vul_test_cleaned.csv"
    )

    save_csv(
        test_quarantine,
        AUDIT_DIR / "pycode_vul_test_conflicts_quarantine.csv"
    )

    # --------------------------------------------------------
    # SAVE CLEANING REPORT
    # --------------------------------------------------------

    report = {
        "project": "IntelliReview",
        "phase": "4.6",
        "cleaning_policy": [
            "Exact duplicates are reduced to one record.",
            "Conflicting exact-code labels are quarantined.",
            "Whitespace-normalized duplicates are retained.",
            "Original source datasets are not modified.",
            "Original test data is preserved except for exact duplicate or conflicting-label handling."
        ],
        "datasets": [
            cpp_report,
            train_report,
            test_report,
        ],
    }

    report_path = (
        AUDIT_DIR / "dataset_cleaning_report.json"
    )

    with open(
        report_path,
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
    print("STEP 4.6 CLEANING COMPLETED")
    print("=" * 65)

    print("\nReport saved:")
    print(report_path)

    print(
        "\nOriginal normalized datasets remain unchanged."
    )


if __name__ == "__main__":
    main()
