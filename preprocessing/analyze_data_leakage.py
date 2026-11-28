
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CPP_FILE = (
    BASE_DIR
    / "data/processed/cpp/diversevul_normalized.csv"
)

PYTHON_TRAIN_FILE = (
    BASE_DIR
    / "data/processed/python/pycode_vul_train_normalized.csv"
)

PYTHON_TEST_FILE = (
    BASE_DIR
    / "data/processed/python/pycode_vul_test_normalized.csv"
)

AUDIT_DIR = BASE_DIR / "data/audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_FILE = AUDIT_DIR / "data_leakage_report.json"


# ============================================================
# LOAD DATASETS
# ============================================================

def load_dataset(path, name):

    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found: {path}"
        )

    print(f"\nLoading {name}...")

    df = pd.read_csv(path)

    required_columns = [
        "code",
        "label",
        "repository",
        "file_path",
        "commit_hash",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    print(f"Records loaded: {len(df)}")

    return df


# ============================================================
# CODE NORMALIZATION
# ============================================================

def normalize_code(code):
    """
    Normalize whitespace for conservative code comparison.

    This does not remove comments or change program logic.
    It is not a semantic-equivalence detector.
    """

    if not isinstance(code, str):
        return ""

    return re.sub(r"\s+", " ", code).strip()


def create_hash(value):
    """
    Generate a SHA-256 fingerprint.
    """

    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def create_code_fingerprints(df):
    """
    Generate exact and whitespace-normalized fingerprints.
    """

    exact_hashes = []
    normalized_hashes = []

    for code in df["code"].fillna("").astype(str):

        exact_hashes.append(
            create_hash(code)
        )

        normalized_code = normalize_code(code)

        normalized_hashes.append(
            create_hash(normalized_code)
        )

    return exact_hashes, normalized_hashes


# ============================================================
# INTERNAL DUPLICATE ANALYSIS
# ============================================================

def analyze_internal_duplicates(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"INTERNAL DUPLICATE ANALYSIS: {dataset_name}")
    print("=" * 65)

    exact_hashes, normalized_hashes = (
        create_code_fingerprints(df)
    )

    exact_duplicates = int(
        pd.Series(exact_hashes).duplicated().sum()
    )

    normalized_duplicates = int(
        pd.Series(normalized_hashes).duplicated().sum()
    )

    result = {
        "dataset": dataset_name,
        "total_records": int(len(df)),
        "exact_duplicate_records": exact_duplicates,
        "whitespace_normalized_duplicate_records": (
            normalized_duplicates
        ),
    }

    print(
        f"Exact duplicate records: {exact_duplicates}"
    )

    print(
        "Whitespace-normalized duplicate records:",
        normalized_duplicates
    )

    return result


# ============================================================
# SET OVERLAP HELPER
# ============================================================

def calculate_overlap(train_values, test_values):

    train_set = {
        str(value)
        for value in train_values
        if pd.notna(value) and str(value).strip()
    }

    test_set = {
        str(value)
        for value in test_values
        if pd.notna(value) and str(value).strip()
    }

    overlap = train_set.intersection(test_set)

    return {
        "training_unique_values": len(train_set),
        "testing_unique_values": len(test_set),
        "overlap_count": len(overlap),
        "overlap_examples": sorted(overlap)[:10],
    }


# ============================================================
# CODE OVERLAP ANALYSIS
# ============================================================

def analyze_code_overlap(train_df, test_df):

    print("\n" + "=" * 65)
    print("PYCODE-VUL TRAIN/TEST CODE OVERLAP")
    print("=" * 65)

    train_exact, train_normalized = (
        create_code_fingerprints(train_df)
    )

    test_exact, test_normalized = (
        create_code_fingerprints(test_df)
    )

    train_exact_set = set(train_exact)
    test_exact_set = set(test_exact)

    train_normalized_set = set(train_normalized)
    test_normalized_set = set(test_normalized)

    exact_overlap = (
        train_exact_set.intersection(test_exact_set)
    )

    normalized_overlap = (
        train_normalized_set.intersection(
            test_normalized_set
        )
    )

    # Count affected rows, not just unique fingerprints.
    exact_train_rows = sum(
        fingerprint in test_exact_set
        for fingerprint in train_exact
    )

    exact_test_rows = sum(
        fingerprint in train_exact_set
        for fingerprint in test_exact
    )

    normalized_train_rows = sum(
        fingerprint in test_normalized_set
        for fingerprint in train_normalized
    )

    normalized_test_rows = sum(
        fingerprint in train_normalized_set
        for fingerprint in test_normalized
    )

    result = {
        "exact_code_overlap": {
            "unique_matching_fingerprints": len(exact_overlap),
            "training_rows_affected": exact_train_rows,
            "testing_rows_affected": exact_test_rows,
        },
        "whitespace_normalized_overlap": {
            "unique_matching_fingerprints": len(
                normalized_overlap
            ),
            "training_rows_affected": normalized_train_rows,
            "testing_rows_affected": normalized_test_rows,
        },
    }

    print(
        "Exact matching fingerprints:",
        len(exact_overlap)
    )

    print(
        "Training rows affected by exact overlap:",
        exact_train_rows
    )

    print(
        "Testing rows affected by exact overlap:",
        exact_test_rows
    )

    print(
        "\nWhitespace-normalized matching fingerprints:",
        len(normalized_overlap)
    )

    print(
        "Training rows affected by normalized overlap:",
        normalized_train_rows
    )

    print(
        "Testing rows affected by normalized overlap:",
        normalized_test_rows
    )

    return result


# ============================================================
# METADATA OVERLAP ANALYSIS
# ============================================================

def analyze_metadata_overlap(train_df, test_df):

    print("\n" + "=" * 65)
    print("PYCODE-VUL METADATA OVERLAP")
    print("=" * 65)

    results = {}

    # Repository overlap
    results["repository"] = calculate_overlap(
        train_df["repository"],
        test_df["repository"]
    )

    # Commit overlap
    results["commit_hash"] = calculate_overlap(
        train_df["commit_hash"],
        test_df["commit_hash"]
    )

    # Repository and file-path combinations
    train_pairs = (
        train_df["repository"].fillna("").astype(str)
        + "||"
        + train_df["file_path"].fillna("").astype(str)
    )

    test_pairs = (
        test_df["repository"].fillna("").astype(str)
        + "||"
        + test_df["file_path"].fillna("").astype(str)
    )

    results["repository_file_path"] = calculate_overlap(
        train_pairs,
        test_pairs
    )

    for field, result in results.items():

        print(f"\n{field}:")

        print(
            "Unique training values:",
            result["training_unique_values"]
        )

        print(
            "Unique testing values:",
            result["testing_unique_values"]
        )

        print(
            "Overlap count:",
            result["overlap_count"]
        )

    return results


# ============================================================
# DUPLICATE LABEL CONFLICT ANALYSIS
# ============================================================

def analyze_label_conflicts(df, dataset_name):

    exact_hashes, _ = create_code_fingerprints(df)

    temp = pd.DataFrame({
        "code_hash": exact_hashes,
        "label": df["label"].values,
    })

    grouped = (
        temp.groupby("code_hash")["label"]
        .nunique()
    )

    conflicting_groups = int(
        (grouped > 1).sum()
    )

    print(
        f"\n{dataset_name} duplicate-code groups "
        f"with conflicting labels: {conflicting_groups}"
    )

    return {
        "dataset": dataset_name,
        "duplicate_code_groups_with_conflicting_labels": (
            conflicting_groups
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - STEP 4.5")
    print("DUPLICATE AND DATA LEAKAGE ANALYSIS")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD DATASETS
    # --------------------------------------------------------

    cpp_df = load_dataset(
        CPP_FILE,
        "DiverseVul"
    )

    train_df = load_dataset(
        PYTHON_TRAIN_FILE,
        "PyCode-Vul Training"
    )

    test_df = load_dataset(
        PYTHON_TEST_FILE,
        "PyCode-Vul Testing"
    )

    # --------------------------------------------------------
    # INTERNAL DUPLICATES
    # --------------------------------------------------------

    internal_results = [
        analyze_internal_duplicates(
            cpp_df,
            "DiverseVul"
        ),
        analyze_internal_duplicates(
            train_df,
            "PyCode-Vul Training"
        ),
        analyze_internal_duplicates(
            test_df,
            "PyCode-Vul Testing"
        ),
    ]

    # --------------------------------------------------------
    # LABEL CONFLICTS
    # --------------------------------------------------------

    label_conflict_results = [
        analyze_label_conflicts(
            cpp_df,
            "DiverseVul"
        ),
        analyze_label_conflicts(
            train_df,
            "PyCode-Vul Training"
        ),
        analyze_label_conflicts(
            test_df,
            "PyCode-Vul Testing"
        ),
    ]

    # --------------------------------------------------------
    # TRAIN/TEST CODE OVERLAP
    # --------------------------------------------------------

    code_overlap_results = analyze_code_overlap(
        train_df,
        test_df
    )

    # --------------------------------------------------------
    # TRAIN/TEST METADATA OVERLAP
    # --------------------------------------------------------

    metadata_results = analyze_metadata_overlap(
        train_df,
        test_df
    )

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report = {
        "project": "IntelliReview",
        "phase": "4.5",
        "purpose": (
            "Duplicate detection and data leakage analysis"
        ),
        "internal_duplicate_analysis": internal_results,
        "label_conflict_analysis": label_conflict_results,
        "python_train_test_code_overlap": code_overlap_results,
        "python_train_test_metadata_overlap": metadata_results,
        "interpretation": {
            "exact_code_overlap": (
                "Matching source code between training "
                "and testing requires investigation."
            ),
            "normalized_code_overlap": (
                "Whitespace-insensitive matches require "
                "investigation."
            ),
            "repository_overlap": (
                "Shared repositories are a potential "
                "leakage indicator, not proof of leakage."
            ),
            "commit_overlap": (
                "Shared commits are a potential "
                "leakage indicator, not proof of leakage."
            ),
            "automatic_deletion": False,
        },
    }

    with open(
        REPORT_FILE,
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
    print("STEP 4.5 ANALYSIS COMPLETED")
    print("=" * 65)

    print("\nReport saved:")
    print(REPORT_FILE)

    print(
        "\nNo records were deleted or modified by this analysis."
    )


if __name__ == "__main__":
    main()
