
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import sklearn


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_DIR = BASE_DIR / "data/audit"

MANIFEST_PATH = MANIFEST_DIR / "dataset_manifest.json"
CHECKSUM_PATH = MANIFEST_DIR / "dataset_checksums.sha256"

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET FILE REGISTRY
# ============================================================

DATASET_FILES = {
    "original_archives": [
        BASE_DIR / "data/raw/cpp/diversevul_20230702.zip",
        BASE_DIR / "data/raw/python/archive (1).zip",
    ],

    "normalized_datasets": [
        BASE_DIR / "data/processed/cpp/diversevul_normalized.csv",
        BASE_DIR / "data/processed/python/pycode_vul_train_normalized.csv",
        BASE_DIR / "data/processed/python/pycode_vul_test_normalized.csv",
    ],

    "cleaned_datasets": [
        BASE_DIR / "data/processed/cpp/diversevul_cleaned.csv",
        BASE_DIR / "data/processed/python/pycode_vul_train_cleaned.csv",
        BASE_DIR / "data/processed/python/pycode_vul_test_cleaned.csv",
    ],

    "final_splits": [
        BASE_DIR / "data/splits/cpp/train.csv",
        BASE_DIR / "data/splits/cpp/validation.csv",
        BASE_DIR / "data/splits/cpp/test.csv",
        BASE_DIR / "data/splits/python/train.csv",
        BASE_DIR / "data/splits/python/validation.csv",
        BASE_DIR / "data/splits/python/test_official.csv",
    ],

    "audit_reports": [
        BASE_DIR / "data/audit/dataset_audit_summary.json",
        BASE_DIR / "data/audit/normalization_report.json",
        BASE_DIR / "data/audit/language_identification_report.json",
        BASE_DIR / "data/audit/data_leakage_report.json",
        BASE_DIR / "data/audit/dataset_cleaning_report.json",
        BASE_DIR / "data/audit/dataset_split_report.json",
    ],
}


# ============================================================
# SHA-256 FILE HASHING
# ============================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# CSV DATASET METADATA
# ============================================================

def inspect_csv(path):

    df = pd.read_csv(path)

    metadata = {
        "records": int(len(df)),
        "columns": df.columns.tolist(),
        "missing_values": {
            str(column): int(count)
            for column, count in df.isna().sum().items()
        },
    }

    if "label" in df.columns:

        labels = pd.to_numeric(
            df["label"],
            errors="coerce"
        )

        metadata["label_distribution"] = {
            str(label): int(count)
            for label, count in (
                labels.value_counts()
                .sort_index()
                .items()
            )
        }

    if "repository" in df.columns:

        metadata["unique_repositories"] = int(
            df["repository"].nunique()
        )

    if "language" in df.columns:

        metadata["language_distribution"] = {
            str(language): int(count)
            for language, count in (
                df["language"]
                .value_counts(dropna=False)
                .items()
            )
        }

    return metadata


# ============================================================
# FILE REGISTRY
# ============================================================

def build_file_registry():

    registry = {}
    checksum_lines = []

    for category, paths in DATASET_FILES.items():

        registry[category] = []

        for path in paths:

            if not path.exists():

                raise FileNotFoundError(
                    f"Required manifest input is missing: {path}"
                )

            relative_path = str(
                path.relative_to(BASE_DIR)
            ).replace("\\", "/")

            file_hash = calculate_sha256(path)

            entry = {
                "file": relative_path,
                "size_bytes": int(path.stat().st_size),
                "sha256": file_hash,
            }

            if path.suffix.lower() == ".csv":
                entry["dataset_metadata"] = inspect_csv(path)

            registry[category].append(entry)

            checksum_lines.append(
                f"{file_hash}  {relative_path}"
            )

            print(f"Verified: {relative_path}")

    return registry, checksum_lines


# ============================================================
# SPLIT CONFIGURATION
# ============================================================

def load_split_configuration():

    path = BASE_DIR / "data/audit/dataset_split_report.json"

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# ENVIRONMENT INFORMATION
# ============================================================

def get_environment():

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "operating_system": platform.platform(),
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - DATASET MANIFEST")
    print("=" * 65)

    # 1. File hashes and metadata
    registry, checksum_lines = build_file_registry()

    # 2. Split configuration
    split_configuration = load_split_configuration()

    # 3. Build manifest
    manifest = {
        "project": "IntelliReview",
        "phase": "4.8",
        "manifest_created_utc": (
            datetime.now(timezone.utc).isoformat()
        ),
        "purpose": (
            "Dataset provenance, integrity verification, "
            "and reproducibility tracking."
        ),

        "dataset_language_scope": {
            "DiverseVul": (
                "Combined C/C++ dataset; not verified "
                "as C++-only."
            ),
            "PyCode-Vul": "Python",
        },

        "files": registry,
        "split_configuration": split_configuration,
        "environment": get_environment(),

        "reproducibility_notes": [
            "Original dataset archives are preserved.",
            "Dataset files are identified by SHA-256 hashes.",
            "DiverseVul uses repository-grouped training, validation and test partitions.",
            "DiverseVul partitions are checked for normalized-code overlap.",
            "DiverseVul does not supply an official test partition; its test partition is created from the cleaned dataset.",
            "PyCode-Vul official test data is preserved.",
            "PyCode-Vul official test repositories overlap with training and validation repositories.",
            "No unseen-repository test claim is made for PyCode-Vul.",
            "Model training has not been performed in Phase 4."
        ],
    }

    # 4. Save manifest
    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            ensure_ascii=False
        )

    # 5. Save checksums
    with open(
        CHECKSUM_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(checksum_lines) + "\n"
        )

    # 6. Display summary
    total_files = sum(
        len(files)
        for files in registry.values()
    )

    print("\n" + "=" * 65)
    print("MANIFEST SUMMARY")
    print("=" * 65)

    print("Files recorded:", total_files)
    print("Python:", platform.python_version())
    print("Pandas:", pd.__version__)
    print("Scikit-learn:", sklearn.__version__)

    print("\nC/C++ splits registered:")
    print(" - train.csv")
    print(" - validation.csv")
    print(" - test.csv")

    print("\nManifest:")
    print(MANIFEST_PATH)

    print("\nChecksums:")
    print(CHECKSUM_PATH)

    print("\nDATASET MANIFEST COMPLETED.")


if __name__ == "__main__":
    main()
