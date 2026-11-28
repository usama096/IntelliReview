
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

CPP_INPUT = (
    BASE_DIR / "data/processed/cpp/diversevul_cleaned.csv"
)

PYTHON_TRAIN_INPUT = (
    BASE_DIR / "data/processed/python/pycode_vul_train_cleaned.csv"
)

PYTHON_TEST_INPUT = (
    BASE_DIR / "data/processed/python/pycode_vul_test_cleaned.csv"
)

CPP_OUTPUT = BASE_DIR / "data/splits/cpp"
PYTHON_OUTPUT = BASE_DIR / "data/splits/python"
AUDIT_DIR = BASE_DIR / "data/audit"

for directory in [CPP_OUTPUT, PYTHON_OUTPUT, AUDIT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# DiverseVul: approximately 20% test, then 20% of
# the remaining data for validation.
CPP_TEST_SIZE = 0.20
CPP_VALIDATION_SIZE_OF_REMAINDER = 0.20
MAX_SPLIT_ATTEMPTS = 1000


# ============================================================
# DATA LOADING
# ============================================================

def load_dataset(path, name):

    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found: {path}"
        )

    df = pd.read_csv(path)

    required = ["code", "label", "repository"]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )

    if df["code"].isna().any():
        raise ValueError(
            f"{name} contains missing source code."
        )

    if df["repository"].isna().any():
        raise ValueError(
            f"{name} contains missing repository values."
        )

    labels = pd.to_numeric(
        df["label"], errors="coerce"
    )

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"{name} contains invalid labels."
        )

    df["label"] = labels.astype(int)

    df["repository"] = (
        df["repository"].astype(str).str.strip()
    )

    if df["repository"].eq("").any():
        raise ValueError(
            f"{name} contains blank repository identifiers."
        )

    return df


# ============================================================
# CODE FINGERPRINTING
# ============================================================

def normalized_code_hash(code):

    normalized = " ".join(str(code).split())

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def code_hashes(df):

    return set(
        df["code"].apply(normalized_code_hash)
    )


# ============================================================
# PYTHON GROUP SPLITTING
# ============================================================

def group_split(df, dataset_name):

    print("\n" + "=" * 65)
    print(f"GROUP SPLITTING: {dataset_name}")
    print("=" * 65)

    df = df.copy().reset_index(drop=True)

    groups = df["repository"].astype(str)

    unique_groups = groups.nunique()

    if unique_groups < 2:
        raise ValueError(
            f"{dataset_name} has fewer than two repositories."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_SEED
    )

    train_indices, validation_indices = next(
        splitter.split(
            df,
            y=df["label"],
            groups=groups
        )
    )

    train_df = df.iloc[train_indices].copy()
    validation_df = df.iloc[validation_indices].copy()

    train_repositories = set(
        train_df["repository"].astype(str)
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
            "Repository leakage detected between training "
            "and validation partitions."
        )

    if train_df["label"].nunique() < 2:
        raise RuntimeError(
            f"{dataset_name} training partition has only one class. "
            "A different group split must be selected."
        )

    if validation_df["label"].nunique() < 2:
        raise RuntimeError(
            f"{dataset_name} validation partition has only one class. "
            "A different group split must be selected."
        )

    print("Original records:", len(df))
    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Training repositories:", len(train_repositories))
    print("Validation repositories:", len(validation_repositories))
    print("Repository overlap:", len(repository_overlap))

    return train_df, validation_df


# ============================================================
# DIVERSEVUL THREE-WAY GROUP SPLITTING
# ============================================================

def group_split_three_way(df):

    df = df.copy().reset_index(drop=True)

    if df["repository"].nunique() < 3:
        raise ValueError(
            "DiverseVul requires at least three repositories "
            "for a three-way repository-grouped split."
        )

    groups = df["repository"].astype(str)

    # --------------------------------------------------------
    # FIRST SPLIT: TRAINING + VALIDATION POOL / TEST
    # --------------------------------------------------------

    test_split_found = False

    for seed in range(
        RANDOM_SEED,
        RANDOM_SEED + MAX_SPLIT_ATTEMPTS
    ):

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=CPP_TEST_SIZE,
            random_state=seed
        )

        remaining_indices, test_indices = next(
            splitter.split(
                df,
                y=df["label"],
                groups=groups
            )
        )

        remaining_df = df.iloc[
            remaining_indices
        ].copy().reset_index(drop=True)

        test_df = df.iloc[
            test_indices
        ].copy().reset_index(drop=True)

        if (
            remaining_df["label"].nunique() == 2
            and test_df["label"].nunique() == 2
        ):
            test_split_found = True
            test_seed = seed
            break

    if not test_split_found:
        raise RuntimeError(
            "Could not create a repository-grouped test split "
            "containing both labels."
        )

    # --------------------------------------------------------
    # SECOND SPLIT: TRAINING / VALIDATION
    # --------------------------------------------------------

    validation_split_found = False

    remaining_groups = (
        remaining_df["repository"].astype(str)
    )

    for seed in range(
        RANDOM_SEED + MAX_SPLIT_ATTEMPTS,
        RANDOM_SEED + (2 * MAX_SPLIT_ATTEMPTS)
    ):

        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=CPP_VALIDATION_SIZE_OF_REMAINDER,
            random_state=seed
        )

        train_indices, validation_indices = next(
            splitter.split(
                remaining_df,
                y=remaining_df["label"],
                groups=remaining_groups
            )
        )

        train_df = remaining_df.iloc[
            train_indices
        ].copy().reset_index(drop=True)

        validation_df = remaining_df.iloc[
            validation_indices
        ].copy().reset_index(drop=True)

        if (
            train_df["label"].nunique() == 2
            and validation_df["label"].nunique() == 2
        ):
            validation_split_found = True
            validation_seed = seed
            break

    if not validation_split_found:
        raise RuntimeError(
            "Could not create repository-grouped training and "
            "validation partitions containing both labels."
        )

    # --------------------------------------------------------
    # REMOVE NORMALIZED-CODE OVERLAP
    # Priority: TEST > VALIDATION > TRAIN
    # --------------------------------------------------------

    test_hashes = code_hashes(test_df)

    validation_overlap_mask = (
        validation_df["code"]
        .apply(normalized_code_hash)
        .isin(test_hashes)
    )

    validation_rows_removed = int(
        validation_overlap_mask.sum()
    )

    validation_df = validation_df.loc[
        ~validation_overlap_mask
    ].copy().reset_index(drop=True)

    heldout_hashes = (
        code_hashes(test_df)
        | code_hashes(validation_df)
    )

    train_overlap_mask = (
        train_df["code"]
        .apply(normalized_code_hash)
        .isin(heldout_hashes)
    )

    train_rows_removed = int(
        train_overlap_mask.sum()
    )

    train_df = train_df.loc[
        ~train_overlap_mask
    ].copy().reset_index(drop=True)

    partitions = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df
    }

    # --------------------------------------------------------
    # VALIDATE PARTITIONS
    # --------------------------------------------------------

    for partition_name, partition_df in partitions.items():

        if partition_df.empty:
            raise RuntimeError(
                f"DiverseVul {partition_name} partition is empty."
            )

        if partition_df["label"].nunique() != 2:
            raise RuntimeError(
                f"DiverseVul {partition_name} partition does not "
                "contain both labels after duplicate filtering."
            )

    # Repository overlap checks
    repository_sets = {
        name: set(partition["repository"].astype(str))
        for name, partition in partitions.items()
    }

    repository_overlaps = {
        "train_validation": len(
            repository_sets["train"] & repository_sets["validation"]
        ),
        "train_test": len(
            repository_sets["train"] & repository_sets["test"]
        ),
        "validation_test": len(
            repository_sets["validation"] & repository_sets["test"]
        )
    }

    if any(repository_overlaps.values()):
        raise RuntimeError(
            f"DiverseVul repository overlap detected: "
            f"{repository_overlaps}"
        )

    # Normalized-code overlap checks
    normalized_hash_sets = {
        name: code_hashes(partition)
        for name, partition in partitions.items()
    }

    code_overlaps = {
        "train_validation": len(
            normalized_hash_sets["train"]
            & normalized_hash_sets["validation"]
        ),
        "train_test": len(
            normalized_hash_sets["train"]
            & normalized_hash_sets["test"]
        ),
        "validation_test": len(
            normalized_hash_sets["validation"]
            & normalized_hash_sets["test"]
        )
    }

    if any(code_overlaps.values()):
        raise RuntimeError(
            f"DiverseVul normalized-code overlap detected: "
            f"{code_overlaps}"
        )

    print("\nDiverseVul three-way split:")
    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Test records:", len(test_df))

    print("Training repositories:", len(repository_sets["train"]))
    print("Validation repositories:", len(repository_sets["validation"]))
    print("Test repositories:", len(repository_sets["test"]))

    print("Training rows removed for code overlap:", train_rows_removed)
    print("Validation rows removed for code overlap:", validation_rows_removed)

    print("Repository overlaps:", repository_overlaps)
    print("Normalized-code overlaps:", code_overlaps)

    split_details = {
        "test_random_seed": test_seed,
        "validation_random_seed": validation_seed,
        "training_rows_removed_due_to_normalized_code_overlap": (
            train_rows_removed
        ),
        "validation_rows_removed_due_to_normalized_code_overlap": (
            validation_rows_removed
        ),
        "repository_overlap_counts": repository_overlaps,
        "normalized_code_overlap_counts": code_overlaps
    }

    return train_df, validation_df, test_df, split_details


# ============================================================
# PYTHON TRAIN/TEST OVERLAP FILTER
# ============================================================

def remove_test_code_overlap(train_df, test_df):

    print("\nChecking PyCode-Vul training/test overlap...")

    train_df = train_df.copy()
    test_df = test_df.copy()

    test_hashes = set(
        test_df["code"].apply(normalized_code_hash)
    )

    train_hashes = train_df["code"].apply(
        normalized_code_hash
    )

    overlap_mask = train_hashes.isin(test_hashes)

    removed = int(overlap_mask.sum())

    filtered_train = train_df.loc[
        ~overlap_mask
    ].copy()

    print("Training rows before filtering:", len(train_df))
    print("Training rows matching test code:", removed)
    print("Training rows after filtering:", len(filtered_train))

    return filtered_train, removed


# ============================================================
# SAVE DATASETS
# ============================================================

def save_dataset(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8"
    )

    print("Saved:", path)
    print("Records:", len(df))


# ============================================================
# STATISTICS
# ============================================================

def dataset_statistics(df):

    return {
        "records": int(len(df)),
        "label_distribution": {
            str(label): int(count)
            for label, count in (
                df["label"].value_counts().sort_index().items()
            )
        },
        "unique_repositories": int(
            df["repository"].nunique()
        ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("INTELLIREVIEW - LEAKAGE-AWARE DATASET SPLITTING")
    print("=" * 65)

    report = {
        "random_seed": RANDOM_SEED,
        "grouping_column": "repository",
        "datasets": {},
    }

    # --------------------------------------------------------
    # 1. DIVERSEVUL: TRAIN / VALIDATION / TEST
    # --------------------------------------------------------

    cpp_df = load_dataset(
        CPP_INPUT,
        "DiverseVul cleaned"
    )

    (
        cpp_train,
        cpp_validation,
        cpp_test,
        cpp_split_details
    ) = group_split_three_way(cpp_df)

    save_dataset(
        cpp_train,
        CPP_OUTPUT / "train.csv"
    )

    save_dataset(
        cpp_validation,
        CPP_OUTPUT / "validation.csv"
    )

    save_dataset(
        cpp_test,
        CPP_OUTPUT / "test.csv"
    )

    report["datasets"]["DiverseVul"] = {
        "train": dataset_statistics(cpp_train),
        "validation": dataset_statistics(cpp_validation),
        "test": dataset_statistics(cpp_test),
        "split_details": cpp_split_details,
        "dataset_language_note": (
            "DiverseVul is a combined C/C++ dataset. The supplied "
            "records do not support claiming that every record is C++."
        )
    }

    # --------------------------------------------------------
    # 2. PYCODE-VUL: EXISTING PROCEDURE
    # --------------------------------------------------------

    python_train = load_dataset(
        PYTHON_TRAIN_INPUT,
        "PyCode-Vul cleaned training"
    )

    python_test = load_dataset(
        PYTHON_TEST_INPUT,
        "PyCode-Vul cleaned testing"
    )

    filtered_train, removed_overlap = (
        remove_test_code_overlap(
            python_train,
            python_test
        )
    )

    if len(filtered_train) == 0:
        raise RuntimeError(
            "No PyCode-Vul training records remain after "
            "overlap filtering."
        )

    python_train_split, python_validation = group_split(
        filtered_train,
        "PyCode-Vul Training"
    )

    # Official test data is preserved unchanged.
    save_dataset(
        python_train_split,
        PYTHON_OUTPUT / "train.csv"
    )

    save_dataset(
        python_validation,
        PYTHON_OUTPUT / "validation.csv"
    )

    save_dataset(
        python_test,
        PYTHON_OUTPUT / "test_official.csv"
    )

    train_repos = set(
        python_train_split["repository"].astype(str)
    )

    validation_repos = set(
        python_validation["repository"].astype(str)
    )

    test_repos = set(
        python_test["repository"].astype(str)
    )

    report["datasets"]["PyCode-Vul"] = {
        "train": dataset_statistics(python_train_split),
        "validation": dataset_statistics(python_validation),
        "official_test": dataset_statistics(python_test),

        "training_rows_removed_due_to_normalized_test_overlap": (
            removed_overlap
        ),

        "train_validation_repository_overlap": len(
            train_repos.intersection(validation_repos)
        ),

        "train_test_repository_overlap": len(
            train_repos.intersection(test_repos)
        ),

        "validation_test_repository_overlap": len(
            validation_repos.intersection(test_repos)
        ),

        "test_limitation": (
            "Official test repositories overlap with training "
            "repositories. This test measures performance on "
            "the supplied benchmark, not unseen-repository "
            "generalization."
        ),
    }

    # --------------------------------------------------------
    # 3. SAVE REPORT
    # --------------------------------------------------------

    report_path = (
        AUDIT_DIR / "dataset_split_report.json"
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
    print("DATASET SPLITTING COMPLETED")
    print("=" * 65)

    print("\nDiverseVul partitions:")
    print("Training:", len(cpp_train))
    print("Validation:", len(cpp_validation))
    print("Test:", len(cpp_test))

    print("\nPyCode-Vul partitions:")
    print("Training:", len(python_train_split))
    print("Validation:", len(python_validation))
    print("Official test:", len(python_test))

    print("\nSplit report:")
    print(report_path)

    print("\nOriginal cleaned datasets were not modified.")


if __name__ == "__main__":
    main()
