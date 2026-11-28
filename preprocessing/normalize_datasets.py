
import hashlib
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CPP_RAW_DIR = BASE_DIR / "data/raw/cpp/extracted"
PYTHON_RAW_DIR = BASE_DIR / "data/raw/python/extracted"

CPP_OUTPUT_DIR = BASE_DIR / "data/processed/cpp"
PYTHON_OUTPUT_DIR = BASE_DIR / "data/processed/python"

AUDIT_DIR = BASE_DIR / "data/audit"

CPP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PYTHON_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# COMMON OUTPUT SCHEMA
# ============================================================

NORMALIZED_COLUMNS = [
    "sample_id",
    "source_dataset",
    "language",
    "code",
    "label",
    "patched_code",
    "repository",
    "file_path",
    "commit_hash",
    "cwe",
    "cve",
    "source_file",
    "message",
    "original_row_index",
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def value_to_string(value):
    """
    Convert metadata values into consistent strings.

    Lists and dictionaries are serialized as JSON.
    Missing values become empty strings.
    """

    if value is None:
        return ""

    if isinstance(value, (list, dict)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True
        )

    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass

    return str(value)


def make_sample_id(dataset_name, code):
    """
    Generate a deterministic sample ID using SHA-256.
    """

    content = f"{dataset_name}\0{code}"

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def get_column(df, column_name):
    """
    Return a column if available, otherwise empty strings.
    """

    if column_name in df.columns:
        return df[column_name]

    return pd.Series(
        [""] * len(df),
        index=df.index
    )


# ============================================================
# COMMON NORMALIZATION FUNCTION
# ============================================================

def normalize_dataframe(
    df,
    dataset_name,
    language,
    code_column,
    label_column,
    patched_column=None,
    repository_column=None,
    file_path_column=None,
    commit_column=None,
    cwe_column=None,
    cve_column=None,
    source_file_column=None,
    message_column=None,
):
    """
    Convert a source dataset into the common schema.

    Original labels are preserved.
    Rows with missing source code or invalid labels are
    excluded and counted in the normalization report.
    """

    if code_column not in df.columns:
        raise ValueError(
            f"Missing source-code column: {code_column}"
        )

    if label_column not in df.columns:
        raise ValueError(
            f"Missing label column: {label_column}"
        )

    normalized = pd.DataFrame(index=df.index)

    # --------------------------------------------------------
    # SOURCE CODE
    # --------------------------------------------------------

    normalized["code"] = (
        df[code_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    # --------------------------------------------------------
    # LABELS
    # --------------------------------------------------------

    numeric_labels = pd.to_numeric(
        df[label_column],
        errors="coerce"
    )

    valid_label_mask = numeric_labels.isin([0, 1])

    valid_code_mask = normalized["code"].ne("")

    valid_mask = (
        valid_label_mask
        & valid_code_mask
    )

    missing_code_count = int(
        (~valid_code_mask).sum()
    )

    invalid_label_count = int(
        (~valid_label_mask).sum()
    )

    excluded_count = int(
        (~valid_mask).sum()
    )

    normalized = normalized.loc[valid_mask].copy()

    normalized["label"] = (
        numeric_labels.loc[valid_mask]
        .astype("int64")
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    normalized["source_dataset"] = dataset_name
    normalized["language"] = language

    if patched_column:
        normalized["patched_code"] = (
            get_column(df, patched_column)
            .loc[valid_mask]
            .apply(value_to_string)
        )
    else:
        normalized["patched_code"] = ""

    metadata_mapping = {
        "repository": repository_column,
        "file_path": file_path_column,
        "commit_hash": commit_column,
        "cwe": cwe_column,
        "cve": cve_column,
        "source_file": source_file_column,
        "message": message_column,
    }

    for output_column, source_column in metadata_mapping.items():

        if source_column:
            normalized[output_column] = (
                get_column(df, source_column)
                .loc[valid_mask]
                .apply(value_to_string)
            )
        else:
            normalized[output_column] = ""

    # --------------------------------------------------------
    # ORIGINAL ROW INDEX
    # --------------------------------------------------------

    normalized["original_row_index"] = (
        normalized.index.astype(str)
    )

    # --------------------------------------------------------
    # SAMPLE IDENTIFIERS
    # --------------------------------------------------------

    normalized["sample_id"] = normalized["code"].apply(
        lambda code: make_sample_id(
            dataset_name,
            code
        )
    )

    # --------------------------------------------------------
    # STANDARD COLUMN ORDER
    # --------------------------------------------------------

    normalized = normalized.reset_index(drop=True)

    normalized = normalized[NORMALIZED_COLUMNS]

    report = {
        "dataset": dataset_name,
        "language": language,
        "original_records": int(len(df)),
        "normalized_records": int(len(normalized)),
        "missing_code_excluded": missing_code_count,
        "invalid_label_excluded": invalid_label_count,
        "excluded_records": excluded_count,
        "label_distribution": {
            str(label): int(count)
            for label, count in normalized["label"]
            .value_counts()
            .sort_index()
            .items()
        },
        "duplicate_code_records_retained": int(
            normalized["code"].duplicated().sum()
        ),
    }

    return normalized, report


# ============================================================
# LOAD DIVERSEVUL
# ============================================================

def load_diversevul():
    """
    Load DiverseVul JSONL records.
    """

    path = CPP_RAW_DIR / "diversevul_20230702.json"

    if not path.exists():
        raise FileNotFoundError(path)

    records = []

    print("\nLoading DiverseVul...")

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

    return pd.DataFrame(records)


# ============================================================
# LOAD PYCODE-VUL
# ============================================================

def load_pycodevul(filename):
    """
    Load a PyCode-Vul CSV file.
    """

    path = PYTHON_RAW_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path)


# ============================================================
# SAVE NORMALIZED DATASET
# ============================================================

def save_normalized(df, output_path):
    """
    Save normalized data without changing original archives.
    """

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Saved: {output_path}")
    print(f"Records: {len(df)}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - STEP 4.3 SCHEMA NORMALIZATION")
    print("=" * 65)

    reports = []

    # --------------------------------------------------------
    # 1. DIVERSEVUL
    # --------------------------------------------------------

    cpp_df = load_diversevul()

    cpp_normalized, cpp_report = normalize_dataframe(
        df=cpp_df,
        dataset_name="DiverseVul",
        language="unknown",
        code_column="func",
        label_column="target",
        repository_column="project",
        commit_column="commit_id",
        cwe_column="cwe",
        message_column="message",
    )

    save_normalized(
        cpp_normalized,
        CPP_OUTPUT_DIR / "diversevul_normalized.csv"
    )

    reports.append(cpp_report)

    # --------------------------------------------------------
    # 2. PYCODE-VUL TRAINING
    # --------------------------------------------------------

    train_df = load_pycodevul(
        "PyCode_Vul- train-set.csv"
    )

    train_normalized, train_report = normalize_dataframe(
        df=train_df,
        dataset_name="PyCode-Vul-Training",
        language="python",
        code_column="vulnerable_function_source",
        label_column="label",
        patched_column="patched_function_source",
        repository_column="repo",
        file_path_column="file_path",
        commit_column="sha",
        cwe_column="predicted_cwe_ids",
        cve_column="cve_ids",
        source_file_column="__source_file",
    )

    save_normalized(
        train_normalized,
        PYTHON_OUTPUT_DIR / "pycode_vul_train_normalized.csv"
    )

    reports.append(train_report)

    # --------------------------------------------------------
    # 3. PYCODE-VUL TESTING
    # --------------------------------------------------------

    test_df = load_pycodevul(
        "PyCode_Vul test-set.csv"
    )

    test_normalized, test_report = normalize_dataframe(
        df=test_df,
        dataset_name="PyCode-Vul-Testing",
        language="python",
        code_column="function_code",
        label_column="class",
        patched_column="patched_function_source",
        repository_column="repo",
        file_path_column="file_path",
        commit_column="sha",
        cwe_column="predicted_cwe_ids",
        cve_column="cve_ids",
        source_file_column="__source_file",
    )

    save_normalized(
        test_normalized,
        PYTHON_OUTPUT_DIR / "pycode_vul_test_normalized.csv"
    )

    reports.append(test_report)

    # --------------------------------------------------------
    # 4. SAVE NORMALIZATION REPORT
    # --------------------------------------------------------

    report_path = (
        AUDIT_DIR / "normalization_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("NORMALIZATION SUMMARY")
    print("=" * 65)

    for report in reports:

        print(f"\nDataset: {report['dataset']}")
        print(
            f"Original records: {report['original_records']}"
        )
        print(
            f"Normalized records: {report['normalized_records']}"
        )
        print(
            f"Excluded records: {report['excluded_records']}"
        )
        print(
            f"Label distribution: {report['label_distribution']}"
        )

    print("\nNormalization report:")
    print(report_path)

    print("\nSTEP 4.3 COMPLETED.")


if __name__ == "__main__":
    main()
