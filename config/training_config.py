from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class TrainingConfig:
    random_seed: int = 17

    # Baseline model
    max_features: int = 100_000
    ngram_range: tuple = (1, 2)
    min_df: int = 2
    max_df: float = 0.95

    # Neural model
    embedding_dim: int = 128
    hidden_dim: int = 128
    dropout: float = 0.3
    batch_size: int = 32
    learning_rate: float = 0.001
    epochs: int = 10

    # Training settings
    num_workers: int = 0
    device: str = "cpu"

    # Paths
    data_dir: Path = PROJECT_ROOT / "data" / "splits"
    model_dir: Path = PROJECT_ROOT / "models"
    results_dir: Path = PROJECT_ROOT / "outputs"


CONFIG = TrainingConfig()


def get_dataset_path(language: str, split: str) -> Path:
    language = language.lower().strip()
    split = split.lower().strip()

    if language not in {"cpp", "python"}:
        raise ValueError("Language must be 'cpp' or 'python'.")

    allowed_splits = {"train", "validation", "test"}

    if split not in allowed_splits:
        raise ValueError(
            "Split must be 'train', 'validation', or 'test'."
        )

    if language == "python" and split == "test":
        filename = "test_official.csv"
    else:
        filename = f"{split}.csv"

    return CONFIG.data_dir / language / filename