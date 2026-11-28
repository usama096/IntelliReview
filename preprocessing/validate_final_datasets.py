
import hashlib
import json
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
AUDIT_DIR = BASE_DIR / "data/audit"

MANIFEST_FILE = AUDIT_DIR / "dataset_manifest.json"
CHECKSUM_FILE = AUDIT_DIR / "dataset_checksums.sha256"

REPORT_FILE = AUDIT_DIR / "final_validation_report.json"

DATASETS = {
    "cpp_train": BASE_DIR / "data/splits/cpp/train.csv",
    "cpp_validation": BASE_DIR / "data/splits/cpp/validation.csv",
    "cpp_test": BASE_DIR / "data/splits/cpp/test.csv",

    "python_train": BASE_DIR / "data/splits/python/train.csv",
    "python_validation": BASE_DIR / "data/splits/python/validation.csv",
    "python_official_test": BASE_DIR / "data/splits/python/test_official.csv",
}


# ============================================================
# HASH FUNCTIONS
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalized_code_hash(code):

    normalized = " ".join(str(code).split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# ============================================================
# LOAD AND VALIDATE DATASETS
# ============================================================

def validate_dataset(name, path):

    print("\n" + "=" * 65)
    print(f"VALIDATING: {name}")
    print("=" * 65)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset missing: {path}"
        )

    df = pd.read_csv(path)

    required_columns = [
        "sample_id",
        "code",
        "label",
        "repository",
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name}: Missing columns {missing_columns}"
        )

    if len(df) == 0:
        raise ValueError(
            f"{name}: Dataset is empty."
        )

    # Source code validation
    empty_code = (
        df["code"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
    )

    empty_code_count = int(empty_code.sum())

    if empty_code_count:
        raise ValueError(
            f"{name}: {empty_code_count} empty code records."
        )

    # Label validation
    labels = pd.to_numeric(
        df["label"],
        errors="coerce"
    )

    invalid_labels = int(
        (~labels.isin([0, 1])).sum()
    )

    if invalid_labels:
        raise ValueError(
            f"{name}: Invalid labels found."
        )

    label_distribution = {
        str(label): int(count)
        for label, count in (
            labels.value_counts().sort_index().items()
        )
    }

    # Both classes required in all three C/C++ partitions
    # and in Python training/validation.
    if name.startswith("cpp_") or name in (
        "python_train",
        "python_validation",
    ):

        if set(labels.unique()) != {0, 1}:
            raise ValueError(
                f"{name}: Both binary classes are required."
            )

    # Repository validation
    missing_repositories = int(
        df["repository"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    if missing_repositories:
        raise ValueError(
            f"{name}: Missing repository values."
        )

    result = {
        "file": str(path.relative_to(BASE_DIR)),
        "records": int(len(df)),
        "label_distribution": label_distribution,
        "unique_repositories": int(
            df["repository"].nunique()
        ),
        "empty_code_records": empty_code_count,
        "invalid_labels": invalid_labels,
        "missing_repositories": missing_repositories,
        "sha256": sha256_file(path),
        "status": "PASS",
    }

    print("Records:", result["records"])
    print("Labels:", label_distribution)
    print("Repositories:", result["unique_repositories"])
    print("Empty code:", empty_code_count)
    print("Invalid labels:", invalid_labels)
    print("Status: PASS")

    return df, result


# ============================================================
# MULTI-PARTITION SEPARATION CHECKS
# ============================================================

def validate_multiple_partitions(partitions, dataset_name):

    print("\n" + "=" * 65)
    print("CHECKING PARTITION SEPARATION:", dataset_name)
    print("=" * 65)

    names = list(partitions.keys())

    repository_sets = {
        name: set(
            df["repository"].astype(str)
        )
        for name, df in partitions.items()
    }

    code_sets = {
        name: set(
            df["code"].apply(normalized_code_hash)
        )
        for name, df in partitions.items()
    }

    repository_overlaps = {}
    code_overlaps = {}

    for i in range(len(names)):

        for j in range(i + 1, len(names)):

            first = names[i]
            second = names[j]

            pair_name = f"{first}_{second}"

            repository_overlap = (
                repository_sets[first]
                & repository_sets[second]
            )

            code_overlap = (
                code_sets[first]
                & code_sets[second]
            )

            repository_overlaps[pair_name] = len(
                repository_overlap
            )

            code_overlaps[pair_name] = len(
                code_overlap
            )

            print(
                f"{first} vs {second}:"
            )

            print(
                "  Repository overlap:",
                len(repository_overlap)
            )

            print(
                "  Normalized-code overlap:",
                len(code_overlap)
            )

            if repository_overlap:
                raise ValueError(
                    f"{dataset_name}: Repository overlap "
                    f"between {first} and {second}."
                )

            if code_overlap:
                raise ValueError(
                    f"{dataset_name}: Normalized-code overlap "
                    f"between {first} and {second}."
                )

    return {
        "repository_overlap_counts": repository_overlaps,
        "normalized_code_overlap_counts": code_overlaps,
        "status": "PASS",
    }


# ============================================================
# OFFICIAL PYTHON TEST INTEGRITY
# ============================================================

def validate_official_test(test_df):

    print("\nChecking official Python test integrity...")

    original_path = (
        BASE_DIR
        / "data/processed/python/pycode_vul_test_cleaned.csv"
    )

    if not original_path.exists():
        raise FileNotFoundError(original_path)

    original_df = pd.read_csv(original_path)

    # Compare all rows and columns, ignoring row order.
    original_hashes = sorted(
        original_df.apply(
            lambda row: hashlib.sha256(
                json.dumps(
                    row.where(pd.notna(row), None).to_dict(),
                    sort_keys=True,
                    default=str
                ).encode("utf-8")
            ).hexdigest(),
            axis=1
        ).tolist()
    )

    test_hashes = sorted(
        test_df.apply(
            lambda row: hashlib.sha256(
                json.dumps(
                    row.where(pd.notna(row), None).to_dict(),
                    sort_keys=True,
                    default=str
                ).encode("utf-8")
            ).hexdigest(),
            axis=1
        ).tolist()
    )

    if original_hashes != test_hashes:
        raise ValueError(
            "Official Python test data differs from its cleaned source."
        )

    print("Official test records:", len(test_df))
    print("Official test integrity: PASS")

    return {
        "records": int(len(test_df)),
        "matches_cleaned_source": True,
        "status": "PASS",
    }


# ============================================================
# MANIFEST AND CHECKSUM VALIDATION
# ============================================================

def validate_manifest_checksums():

    print("\nChecking manifest and checksum integrity...")

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    if not CHECKSUM_FILE.exists():
        raise FileNotFoundError(CHECKSUM_FILE)

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    # Read checksum file
    checksum_entries = {}

    with open(
        CHECKSUM_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split(None, 1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid checksum line: {line}"
                )

            file_hash, relative_path = parts

            relative_path = relative_path.lstrip("*")

            if relative_path in checksum_entries:
                raise ValueError(
                    f"Duplicate checksum entry: {relative_path}"
                )

            checksum_entries[relative_path] = file_hash

    checksum_failures = []
    checked_files = 0
    manifest_paths = set()

    # Verify every file recorded in the manifest
    for category, entries in manifest["files"].items():

        for entry in entries:

            relative_path = entry["file"]
            manifest_paths.add(relative_path)

            path = BASE_DIR / relative_path

            if not path.exists():

                checksum_failures.append(
                    f"Missing file: {relative_path}"
                )
                continue

            actual_hash = sha256_file(path)

            if actual_hash != entry["sha256"]:

                checksum_failures.append(
                    f"Manifest hash mismatch: {relative_path}"
                )

            if relative_path not in checksum_entries:

                checksum_failures.append(
                    f"Missing checksum entry: {relative_path}"
                )

            elif checksum_entries[relative_path] != actual_hash:

                checksum_failures.append(
                    f"Checksum file mismatch: {relative_path}"
                )

            checked_files += 1

    # Check for extra entries in checksum file
    extra_entries = (
        set(checksum_entries.keys()) - manifest_paths
    )

    if extra_entries:

        for relative_path in sorted(extra_entries):

            checksum_failures.append(
                f"Checksum entry not recorded in manifest: {relative_path}"
            )

    if checksum_failures:

        raise ValueError(
            "Manifest integrity check failed:\n"
            + "\n".join(checksum_failures)
        )

    # Ensure all six final split files are registered
    required_splits = {
        "data/splits/cpp/train.csv",
        "data/splits/cpp/validation.csv",
        "data/splits/cpp/test.csv",
        "data/splits/python/train.csv",
        "data/splits/python/validation.csv",
        "data/splits/python/test_official.csv",
    }

    missing_splits = required_splits - manifest_paths

    if missing_splits:

        raise ValueError(
            "Manifest does not register all final splits:\n"
            + "\n".join(sorted(missing_splits))
        )

    print("Files verified:", checked_files)
    print("All six final splits registered: YES")
    print("Manifest checksums: PASS")

    return {
        "files_verified": checked_files,
        "final_split_files_registered": len(required_splits),
        "status": "PASS",
    }


# ============================================================
# PYTHON OFFICIAL TEST REPOSITORY LIMITATION
# ============================================================

def inspect_python_test_repository_overlap(
    train_df,
    validation_df,
    test_df
):

    train_repos = set(
        train_df["repository"].astype(str)
    )

    validation_repos = set(
        validation_df["repository"].astype(str)
    )

    test_repos = set(
        test_df["repository"].astype(str)
    )

    result = {
        "train_test": len(
            train_repos.intersection(test_repos)
        ),
        "validation_test": len(
            validation_repos.intersection(test_repos)
        ),
        "interpretation": (
            "Official test repositories overlap with training "
            "and/or validation repositories. This is not an "
            "unseen-repository evaluation."
        ),
    }

    print("\nPython official test repository overlap:")
    print("Training/test:", result["train_test"])
    print("Validation/test:", result["validation_test"])

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - FINAL DATASET VALIDATION")
    print("=" * 65)

    loaded = {}
    dataset_results = {}

    # --------------------------------------------------------
    # 1. VALIDATE ALL SIX FINAL SPLITS
    # --------------------------------------------------------

    for name, path in DATASETS.items():

        df, result = validate_dataset(
            name,
            path
        )

        loaded[name] = df
        dataset_results[name] = result

    # --------------------------------------------------------
    # 2. VALIDATE ALL THREE DIVERSEVUL PARTITIONS
    # --------------------------------------------------------

    cpp_partition = validate_multiple_partitions(
        {
            "train": loaded["cpp_train"],
            "validation": loaded["cpp_validation"],
            "test": loaded["cpp_test"],
        },
        "DiverseVul"
    )

    # --------------------------------------------------------
    # 3. VALIDATE PYTHON TRAIN / VALIDATION SEPARATION
    # --------------------------------------------------------

    python_partition = validate_multiple_partitions(
        {
            "train": loaded["python_train"],
            "validation": loaded["python_validation"],
        },
        "PyCode-Vul training and validation"
    )

    # --------------------------------------------------------
    # 4. OFFICIAL PYTHON TEST INTEGRITY
    # --------------------------------------------------------

    official_test_integrity = validate_official_test(
        loaded["python_official_test"]
    )

    # --------------------------------------------------------
    # 5. MANIFEST AND CHECKSUM VALIDATION
    # --------------------------------------------------------

    checksum_result = validate_manifest_checksums()

    # --------------------------------------------------------
    # 6. PYTHON OFFICIAL TEST REPOSITORY LIMITATION
    # --------------------------------------------------------

    test_repository_overlap = (
        inspect_python_test_repository_overlap(
            loaded["python_train"],
            loaded["python_validation"],
            loaded["python_official_test"]
        )
    )

    # --------------------------------------------------------
    # 7. FINAL REPORT
    # --------------------------------------------------------

    report = {
        "project": "IntelliReview",
        "phase": "4.9",
        "validation_status": "PASS",

        "datasets": dataset_results,

        "partition_checks": {
            "DiverseVul_three_way": cpp_partition,
            "PyCode-Vul_train_validation": python_partition,
        },

        "official_test_integrity": official_test_integrity,
        "manifest_integrity": checksum_result,

        "official_test_repository_overlap": (
            test_repository_overlap
        ),

        "limitations": [
            "DiverseVul is a combined C/C++ dataset, not verified C++-only.",
            "DiverseVul test partition is a repository-grouped holdout created from the cleaned dataset, not an official supplied test set.",
            "PyCode-Vul official test repositories overlap with training and validation repositories.",
            "The official PyCode-Vul test set is not an unseen-repository evaluation.",
        ],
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
    print("FINAL VALIDATION PASSED")
    print("=" * 65)

    print("\nReport saved:")
    print(REPORT_FILE)

    print("\nPHASE 4 VALIDATION COMPLETED.")


if __name__ == "__main__":
    main()
