from dataclasses import dataclass

import pandas as pd

from config.training_config import get_dataset_path


REQUIRED_COLUMNS = {
    "code",
    "label",
    "repository",
}


@dataclass
class DatasetInfo:
    language: str
    split: str
    dataframe: pd.DataFrame

    @property
    def size(self) -> int:
        return len(self.dataframe)

    @property
    def label_distribution(self) -> dict:
        return (
            self.dataframe["label"]
            .value_counts()
            .sort_index()
            .to_dict()
        )


def load_dataset(language: str, split: str) -> DatasetInfo:
    """
    Load and validate one dataset partition.

    Supported:
        cpp: train, validation, test
        python: train, validation, test
    """

    path = get_dataset_path(language, split)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    dataframe = pd.read_csv(
        path,
        low_memory=False
    )

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns in {path}: "
            f"{sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError(
            f"Dataset is empty: {path}"
        )

    if dataframe["code"].isna().any():
        raise ValueError(
            f"Missing source code detected in {path}"
        )

    if dataframe["repository"].isna().any():
        raise ValueError(
            f"Missing repository information in {path}"
        )

    if dataframe["label"].isna().any():
        raise ValueError(
            f"Missing labels detected in {path}"
        )

    dataframe["label"] = pd.to_numeric(
        dataframe["label"],
        errors="raise"
    )

    if not dataframe["label"].isin([0, 1]).all():
        raise ValueError(
            f"Invalid labels detected in {path}. "
            "Expected binary labels 0 and 1."
        )

    dataframe["label"] = dataframe["label"].astype("int64")

    dataframe["code"] = dataframe["code"].astype(str)

    if dataframe["code"].str.strip().eq("").any():
        raise ValueError(
            f"Empty source code detected in {path}"
        )

    return DatasetInfo(
        language=language,
        split=split,
        dataframe=dataframe
    )


def load_all_datasets() -> dict:
    """
    Load all six prepared dataset partitions.
    """

    datasets = {}

    for language in ("cpp", "python"):
        for split in ("train", "validation", "test"):
            datasets[f"{language}_{split}"] = load_dataset(
                language,
                split
            )

    return datasets


def print_dataset_summary(dataset: DatasetInfo) -> None:
    print(f"\nLanguage: {dataset.language}")
    print(f"Split: {dataset.split}")
    print(f"Total records: {dataset.size}")
    print(f"Label distribution: {dataset.label_distribution}")