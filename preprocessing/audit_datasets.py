
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CPP_DATASET = (
    BASE_DIR
    / "data/raw/cpp/extracted/diversevul_20230702.json"
)

PYTHON_DATASET_DIR = (
    BASE_DIR / "data/raw/python/extracted"
)

AUDIT_DIR = BASE_DIR / "data/audit"

AUDIT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DIVERSEVUL JSONL LOADER
# ============================================================

def load_diversevul():
    """
    Load DiverseVul JSONL records using Python's JSON parser.

    Python's built-in parser supports arbitrarily large integers.
    Each non-empty line is treated as an independent JSON record.
    """

    if not CPP_DATASET.exists():
        raise FileNotFoundError(
            f"DiverseVul dataset not found: {CPP_DATASET}"
        )

    records = []

    print("\nLoading DiverseVul dataset...")

    with open(
        CPP_DATASET,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    raise ValueError(
                        "Expected a JSON object."
                    )

                records.append(record)

            except (json.JSONDecodeError, ValueError) as error:

                raise ValueError(
                    f"Invalid JSON at line {line_number}: {error}"
                ) from error

    print(
        f"DiverseVul records loaded: {len(records)}"
    )

    return pd.DataFrame(records)


# ============================================================
# PYCODE-VUL CSV LOADER
# ============================================================

def load_pycodevul(filename):
    """
    Load a PyCode-Vul CSV file.
    """

    path = PYTHON_DATASET_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"PyCode-Vul file not found: {path}"
        )

    print(f"\nLoading {filename}...")

    df = pd.read_csv(path)

    print(
        f"Records loaded: {len(df)}"
    )

    return df


# ============================================================
# DUPLICATE SOURCE-CODE DETECTION
# ============================================================

def count_duplicate_code(df):
    """
    Count duplicate source-code values.

    Supports DiverseVul's 'func' and PyCode-Vul's
    possible 'function_code' and 'vulnerable_function_source'
    columns.

    Does not use DataFrame.duplicated() across list-valued
    metadata columns.
    """

    possible_columns = [
        "func",
        "code",
        "function_code",
        "vulnerable_function_source"
    ]

    for column in possible_columns:

        if column in df.columns:

            return int(
                df[column].duplicated().sum()
            )

    return None


# ============================================================
# DATASET AUDIT
# ============================================================

def audit_dataframe(name, df):
    """
    Print and save dataset statistics.
    """

    print("\n" + "=" * 65)
    print(f"DATASET AUDIT: {name}")
    print("=" * 65)

    print("\nTotal records:")
    print(len(df))

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    missing_values = df.isna().sum()
    print(missing_values.to_string())

    duplicate_count = count_duplicate_code(df)

    print("\nDuplicate source-code records:")
    print(
        duplicate_count
        if duplicate_count is not None
        else "Source-code column not identified"
    )

    print("\nLabel distributions:")

    label_columns = [
        "target",
        "label",
        "class",
        "vulnerable"
    ]

    label_summary = {}

    for column in label_columns:

        if column in df.columns:

            distribution = (
                df[column]
                .value_counts(dropna=False)
            )

            print(f"\n{column}:")
            print(distribution.to_string())

            label_summary[column] = {
                str(key): int(value)
                for key, value in distribution.items()
            }

    print("\nFirst two records:")
    print(
        df.head(2).to_string(
            max_cols=12,
            max_colwidth=100
        )
    )

    return {
        "dataset": name,
        "total_records": int(len(df)),
        "columns": df.columns.tolist(),
        "missing_values": {
            str(key): int(value)
            for key, value in missing_values.items()
        },
        "duplicate_source_code": duplicate_count,
        "label_distributions": label_summary
    }


# ============================================================
# SAVE AUDIT RESULTS
# ============================================================

def save_audit(name, df, summary):
    """
    Save dataset audit summary and sample records.
    """

    safe_name = (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    summary_path = (
        AUDIT_DIR / f"{safe_name}_summary.json"
    )

    sample_path = (
        AUDIT_DIR / f"{safe_name}_sample.csv"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save only a small inspection sample.
    # Original dataset remains unchanged.
    df.head(100).to_csv(
        sample_path,
        index=False
    )

    print("\nAudit files saved:")
    print(summary_path)
    print(sample_path)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - PHASE 4 DATASET AUDIT")
    print("=" * 65)

    summaries = []

    # --------------------------------------------------------
    # 1. DIVERSEVUL
    # --------------------------------------------------------

    cpp_df = load_diversevul()

    cpp_summary = audit_dataframe(
        "DiverseVul",
        cpp_df
    )

    save_audit(
        "DiverseVul",
        cpp_df,
        cpp_summary
    )

    summaries.append(cpp_summary)

    # --------------------------------------------------------
    # 2. PYCODE-VUL TRAINING
    # --------------------------------------------------------

    train_df = load_pycodevul(
        "PyCode_Vul- train-set.csv"
    )

    train_summary = audit_dataframe(
        "PyCode-Vul Training",
        train_df
    )

    save_audit(
        "PyCode-Vul Training",
        train_df,
        train_summary
    )

    summaries.append(train_summary)

    # --------------------------------------------------------
    # 3. PYCODE-VUL TESTING
    # --------------------------------------------------------

    test_df = load_pycodevul(
        "PyCode_Vul test-set.csv"
    )

    test_summary = audit_dataframe(
        "PyCode-Vul Testing",
        test_df
    )

    save_audit(
        "PyCode-Vul Testing",
        test_df,
        test_summary
    )

    summaries.append(test_summary)

    # --------------------------------------------------------
    # 4. COMBINED AUDIT REPORT
    # --------------------------------------------------------

    combined_path = (
        AUDIT_DIR / "dataset_audit_summary.json"
    )

    with open(
        combined_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summaries,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("DATASET AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nCombined report:")
    print(combined_path)


if __name__ == "__main__":
    main()
