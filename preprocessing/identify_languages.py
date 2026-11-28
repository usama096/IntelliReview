
import json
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


# ============================================================
# DATASET LANGUAGE DEFINITIONS
# ============================================================

DATASETS = [
    {
        "name": "DiverseVul",
        "path": CPP_FILE,
        "language": "c_cpp",
        "method": (
            "Dataset-level identification based on the "
            "original DiverseVul research paper, which "
            "describes the dataset as C/C++ source code."
        ),
        "limitation": (
            "The original dataset does not provide a "
            "per-function C-versus-C++ language label. "
            "Individual records cannot reliably be separated."
        ),
    },
    {
        "name": "PyCode-Vul Training",
        "path": PYTHON_TRAIN_FILE,
        "language": "python",
        "method": (
            "Dataset-level identification based on the "
            "PyCode-Vul Python source-code dataset and "
            "its function-source fields."
        ),
        "limitation": (
            "The language label is assigned at dataset level; "
            "this script does not independently parse every "
            "function."
        ),
    },
    {
        "name": "PyCode-Vul Testing",
        "path": PYTHON_TEST_FILE,
        "language": "python",
        "method": (
            "Dataset-level identification based on the "
            "PyCode-Vul Python source-code dataset and "
            "its function-code field."
        ),
        "limitation": (
            "The language label is assigned at dataset level; "
            "this script does not independently parse every "
            "function."
        ),
    },
]


# ============================================================
# VALIDATE AND LABEL DATASET
# ============================================================

def identify_dataset_language(dataset):
    """
    Assign a documented dataset-level language label.

    This function does not claim to distinguish C from C++.
    """

    name = dataset["name"]
    path = dataset["path"]
    language = dataset["language"]

    print("\n" + "=" * 65)
    print(f"LANGUAGE IDENTIFICATION: {name}")
    print("=" * 65)

    if not path.exists():
        raise FileNotFoundError(
            f"Normalized dataset not found: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "sample_id",
        "code",
        "label",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: "
            f"{missing_columns}"
        )

    # Check for empty source-code records.
    empty_code_count = int(
        df["code"].fillna("").astype(str).str.strip().eq("").sum()
    )

    if empty_code_count:
        raise ValueError(
            f"{name} contains {empty_code_count} empty code records. "
            "Resolve these before proceeding."
        )

    # Check binary labels.
    labels = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    invalid_label_count = int(
        (~labels.isin([0, 1])).sum()
    )

    if invalid_label_count:
        raise ValueError(
            f"{name} contains {invalid_label_count} "
            "invalid binary labels."
        )

    # Assign documented language label.
    df["language"] = language

    # Preserve all other normalized columns.
    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    label_distribution = {
        str(label): int(count)
        for label, count in (
            labels.value_counts().sort_index().items()
        )
    }

    result = {
        "dataset": name,
        "file": str(path.relative_to(BASE_DIR)),
        "records": int(len(df)),
        "language": language,
        "identification_level": "dataset",
        "identification_method": dataset["method"],
        "limitation": dataset["limitation"],
        "empty_code_records": empty_code_count,
        "invalid_labels": invalid_label_count,
        "label_distribution": label_distribution,
        "language_assignment_verified": True,
    }

    print(f"Records: {len(df)}")
    print(f"Assigned language: {language}")
    print(f"Empty code records: {empty_code_count}")
    print(f"Invalid labels: {invalid_label_count}")
    print(f"Label distribution: {label_distribution}")
    print(f"Updated file: {path}")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - STEP 4.4")
    print("PROGRAMMING-LANGUAGE IDENTIFICATION")
    print("=" * 65)

    results = []

    for dataset in DATASETS:

        result = identify_dataset_language(dataset)

        results.append(result)

    # --------------------------------------------------------
    # SAVE LANGUAGE IDENTIFICATION REPORT
    # --------------------------------------------------------

    report_path = (
        AUDIT_DIR / "language_identification_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("LANGUAGE IDENTIFICATION SUMMARY")
    print("=" * 65)

    for result in results:

        print(
            f"{result['dataset']}: "
            f"{result['records']} records "
            f"-> {result['language']}"
        )

    print("\nReport saved:")
    print(report_path)

    print("\nSTEP 4.4 COMPLETED.")


if __name__ == "__main__":
    main()
