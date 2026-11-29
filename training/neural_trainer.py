
import argparse
import gc
import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from config.training_config import CONFIG
from training.dataset_loader import load_dataset
from training.neural_model import (
    BiLSTMAttention,
    CodeVocabulary,
)
from training.reproducibility import set_reproducibility
from utils.metrics import calculate_metrics


PATIENCE = 3
MIN_DELTA = 1e-4
GRADIENT_CLIP = 1.0
TOKEN_CACHE_SIZE = 512


def get_artifact_directories():
    """Create and return local model and result directories."""
    artifact_root = Path(
        os.environ.get(
            "INTELLIREVIEW_ARTIFACT_DIR",
            str(CONFIG.model_dir.parent),
        )
    )

    model_directory = artifact_root / "models" / "neural"
    results_directory = artifact_root / "outputs" / "neural"

    model_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)

    return model_directory, results_directory


def save_checkpoint(path: Path, state: dict) -> None:
    """Save a checkpoint through a temporary file."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary_path)
    temporary_path.replace(path)


def save_json(path: Path, data: dict) -> None:
    """Write JSON safely through a temporary file."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


class CodeDataset(Dataset):
    """
    Dataset that retains the complete source-code partition.

    Tokenization is performed lazily. A bounded LRU cache keeps
    recently encoded samples available without caching the
    entire dataset in RAM.
    """

    def __init__(self, dataframe, vocabulary):
        self.codes = dataframe["code"].tolist()
        self.labels = dataframe["label"].to_numpy(dtype=np.float32)

        self.vocabulary = vocabulary
        self.max_length = CONFIG.max_sequence_length

        self.cache = OrderedDict()

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, index):
        if index in self.cache:
            token_ids = self.cache.pop(index)
            self.cache[index] = token_ids
        else:
            token_ids = self.vocabulary.encode(
                self.codes[index],
                max_length=self.max_length,
            )

            self.cache[index] = token_ids

            if len(self.cache) > TOKEN_CACHE_SIZE:
                self.cache.popitem(last=False)

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )


def collate_batch(batch):
    """Pad token sequences within a batch."""
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long,
    )

    padded_sequences = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0,
    )

    return padded_sequences, lengths, torch.stack(labels)


def create_loader(dataset, shuffle):
    """Create a DataLoader from an existing CodeDataset."""
    return DataLoader(
        dataset,
        batch_size=CONFIG.batch_size,
        shuffle=shuffle,
        num_workers=CONFIG.num_workers,
        collate_fn=collate_batch,
        pin_memory=False,
        persistent_workers=False,
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):
    """Run one complete training or validation epoch."""
    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    for token_ids, lengths, labels in loader:
        token_ids = token_ids.to(device)
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits, _ = model(token_ids, lengths)
            loss = criterion(logits, labels)

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=GRADIENT_CLIP,
                )

                optimizer.step()

        total_loss += loss.detach().item() * labels.size(0)

        probabilities = torch.sigmoid(logits.detach())

        all_labels.extend(
            labels.detach().cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.cpu().numpy().tolist()
        )

    if len(loader.dataset) == 0:
        raise ValueError("Cannot run an epoch on an empty dataset.")

    average_loss = total_loss / len(loader.dataset)

    return (
        average_loss,
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_probabilities, dtype=np.float64),
    )


def restore_random_states(checkpoint):
    """Restore random states when resuming training."""
    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])


def get_random_states():
    """Capture random states for checkpoint recovery."""
    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }


def load_or_build_vocabulary(
    train_df,
    vocabulary_path,
    resume,
):
    """Load a saved vocabulary or build it from training data only."""
    if resume and vocabulary_path.exists():
        with vocabulary_path.open("r", encoding="utf-8") as file:
            vocabulary = CodeVocabulary.from_dict(json.load(file))

        print("Restored saved training vocabulary.")
        return vocabulary

    vocabulary = CodeVocabulary(
        max_size=CONFIG.vocabulary_size,
        min_frequency=CONFIG.minimum_token_frequency,
    )

    print("Building vocabulary from the complete training partition...")

    vocabulary.build(train_df["code"])

    save_json(
        vocabulary_path,
        vocabulary.to_dict(),
    )

    print(f"Vocabulary size: {len(vocabulary):,}")

    return vocabulary


def load_training_data(language, vocabulary_path, resume):
    """
    Load the complete training partition.

    The complete CSV is loaded into Pandas. After vocabulary
    construction and dataset preparation, unnecessary DataFrame
    structures are released.
    """
    print("\nLoading complete training dataset...")

    train_df = load_dataset(
        language,
        "train",
    ).dataframe

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    training_samples = len(train_df)

    label_counts = train_df["label"].value_counts()

    negatives = int(label_counts.get(0, 0))
    positives = int(label_counts.get(1, 0))

    if negatives == 0 or positives == 0:
        raise ValueError(
            "Training data must contain both label classes."
        )

    positive_weight = negatives / positives

    print(f"Training samples: {training_samples:,}")
    print(f"Class 0 samples: {negatives:,}")
    print(f"Class 1 samples: {positives:,}")

    vocabulary = load_or_build_vocabulary(
        train_df,
        vocabulary_path,
        resume,
    )

    train_dataset = CodeDataset(
        train_df,
        vocabulary,
    )

    del train_df
    gc.collect()

    print("Training dataset prepared.")

    return (
        train_dataset,
        vocabulary,
        positive_weight,
        training_samples,
    )


def load_validation_data(language, vocabulary):
    """
    Load the complete validation partition.

    Validation data is encoded using the training vocabulary.
    It is never used to construct or update the vocabulary.
    """
    print("\nLoading complete validation dataset...")

    validation_df = load_dataset(
        language,
        "validation",
    ).dataframe

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    validation_samples = len(validation_df)

    validation_dataset = CodeDataset(
        validation_df,
        vocabulary,
    )

    del validation_df
    gc.collect()

    print(f"Validation samples: {validation_samples:,}")
    print("Validation dataset prepared.")

    return validation_dataset, validation_samples


def train_neural_model(language: str, resume: bool = False) -> dict:
    """
    Train one language-specific BiLSTM + Attention model.

    Full training and validation partitions are loaded without
    chunking or downsampling.

    Best checkpoint selection and early stopping use validation
    PR-AUC. Validation loss is also recorded.
    """
    language = language.lower().strip()

    if language not in {"cpp", "python"}:
        raise ValueError("Language must be 'cpp' or 'python'.")

    set_reproducibility(CONFIG.random_seed)

    device = torch.device(CONFIG.device)

    if device.type != "cpu":
        raise ValueError(
            "This configuration is intended for CPU training. "
            "Set CONFIG.device to 'cpu'."
        )

    model_directory, results_directory = get_artifact_directories()

    checkpoint_path = model_directory / f"{language}_latest.pt"
    best_model_path = model_directory / f"{language}_best.pt"
    vocabulary_path = model_directory / f"{language}_vocabulary.json"
    history_path = results_directory / f"{language}_history.json"
    config_path = results_directory / f"{language}_experiment_config.json"

    print("\n" + "=" * 60)
    print(f"INTELLIREVIEW NEURAL TRAINING: {language.upper()}")
    print(f"Device: {device}")
    print(f"Batch size: {CONFIG.batch_size}")
    print(f"Maximum sequence length: {CONFIG.max_sequence_length}")
    print(f"Embedding dimension: {CONFIG.embedding_dim}")
    print(f"Hidden dimension: {CONFIG.hidden_dim}")
    print(f"LSTM layers: {CONFIG.num_layers}")
    print("Dataset loading: FULL PARTITIONS")
    print("Checkpoint selection: VALIDATION PR-AUC")
    print("=" * 60)

    (
        train_dataset,
        vocabulary,
        positive_weight,
        training_samples,
    ) = load_training_data(
        language,
        vocabulary_path,
        resume,
    )

    validation_dataset, validation_samples = load_validation_data(
        language,
        vocabulary,
    )

    print("\nPreparing data loaders...")

    train_loader = create_loader(
        train_dataset,
        shuffle=True,
    )

    validation_loader = create_loader(
        validation_dataset,
        shuffle=False,
    )

    print(f"Training batches per epoch: {len(train_loader):,}")
    print(f"Validation batches per epoch: {len(validation_loader):,}")

    model_parameters = {
        "vocab_size": len(vocabulary),
        "embedding_dim": CONFIG.embedding_dim,
        "hidden_dim": CONFIG.hidden_dim,
        "dropout": CONFIG.dropout,
        "num_layers": CONFIG.num_layers,
    }

    model = BiLSTMAttention(
        **model_parameters
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            positive_weight,
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=1,
        min_lr=1e-6,
    )

    start_epoch = 1
    best_validation_loss = float("inf")
    best_validation_pr_auc = float("-inf")
    patience_counter = 0
    best_results = None
    history = []
    total_training_seconds = 0.0

    if resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No recovery checkpoint found: {checkpoint_path}"
            )

        print("\nRestoring interrupted training...")

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        if checkpoint["language"] != language:
            raise ValueError(
                "Checkpoint language does not match requested language."
            )

        if checkpoint["model_parameters"] != model_parameters:
            raise ValueError(
                "Model configuration differs from saved checkpoint."
            )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        best_validation_loss = checkpoint["best_validation_loss"]

        best_validation_pr_auc = checkpoint.get(
            "best_validation_pr_auc",
            float("-inf"),
        )

        patience_counter = checkpoint["patience_counter"]
        best_results = checkpoint["best_results"]
        history = checkpoint["history"]
        total_training_seconds = checkpoint["total_training_seconds"]

        restore_random_states(checkpoint)

        print(f"Resuming from epoch {start_epoch}.")

    experiment_config = {
        "language": language,
        "random_seed": CONFIG.random_seed,
        "device": str(device),
        "training_samples": training_samples,
        "validation_samples": validation_samples,
        "vocabulary_size": len(vocabulary),
        "model_parameters": model_parameters,
        "max_sequence_length": CONFIG.max_sequence_length,
        "batch_size": CONFIG.batch_size,
        "learning_rate": CONFIG.learning_rate,
        "maximum_epochs": CONFIG.epochs,
        "early_stopping_patience": PATIENCE,
        "positive_class_weight": positive_weight,
        "selection_metric": "validation_pr_auc",
        "early_stopping_metric": "validation_pr_auc",
        "dataset_loading": "full_partitions",
    }

    save_json(config_path, experiment_config)

    for epoch in range(start_epoch, CONFIG.epochs + 1):
        epoch_start = time.time()

        train_loss, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )

        validation_loss, y_true, y_probability = run_epoch(
            model,
            validation_loader,
            criterion,
            None,
            device,
        )

        y_predictions = (
            y_probability >= 0.5
        ).astype(int)

        metrics = calculate_metrics(
            y_true,
            y_predictions,
            y_probability,
        )

        current_pr_auc = float(metrics["pr_auc"])

        if not np.isfinite(current_pr_auc):
            raise ValueError(
                "Validation PR-AUC is not finite. "
                "Check validation labels and prediction probabilities."
            )

        scheduler.step(validation_loss)

        epoch_seconds = time.time() - epoch_start
        total_training_seconds += epoch_seconds

        epoch_results = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_loss": float(validation_loss),
            "learning_rate": float(
                optimizer.param_groups[0]["lr"]
            ),
            "epoch_seconds": float(epoch_seconds),
            "validation_metrics": metrics,
        }

        history.append(epoch_results)

        print(f"\nEpoch {epoch}/{CONFIG.epochs}")
        print(f"Training loss: {train_loss:.5f}")
        print(f"Validation loss: {validation_loss:.5f}")
        print(f"Validation F1: {metrics['f1']:.5f}")
        print(f"Validation PR-AUC: {current_pr_auc:.5f}")
        print(
            f"Learning rate: "
            f"{optimizer.param_groups[0]['lr']:.7f}"
        )
        print(f"Epoch time: {epoch_seconds:.2f} seconds")

        # Select the best checkpoint using validation PR-AUC.
        improved = (
            current_pr_auc
            > best_validation_pr_auc + MIN_DELTA
        )

        if improved:
            best_validation_loss = float(validation_loss)
            best_validation_pr_auc = current_pr_auc
            best_results = metrics
            patience_counter = 0

            save_checkpoint(
                best_model_path,
                {
                    "model_state_dict": model.state_dict(),
                    "model_parameters": model_parameters,
                    "language": language,
                    "best_epoch": epoch,
                    "best_validation_loss": best_validation_loss,
                    "best_validation_pr_auc": best_validation_pr_auc,
                    "validation_metrics": best_results,
                    "selection_metric": "validation_pr_auc",
                    "random_seed": CONFIG.random_seed,
                },
            )

            print("Best model checkpoint saved.")

        else:
            patience_counter += 1

            print(
                f"No PR-AUC improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save recovery state after every completed epoch.
        recovery_state = {
            "language": language,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_parameters": model_parameters,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_loss": best_validation_loss,
            "best_validation_pr_auc": best_validation_pr_auc,
            "patience_counter": patience_counter,
            "best_results": best_results,
            "history": history,
            "total_training_seconds": total_training_seconds,
            **get_random_states(),
        }

        save_checkpoint(
            checkpoint_path,
            recovery_state,
        )

        best_epoch = (
            max(
                history,
                key=lambda item: item["validation_metrics"]["pr_auc"],
            )["epoch"]
            if history else None
        )

        save_json(
            history_path,
            {
                **experiment_config,
                "best_epoch": best_epoch,
                "best_validation_loss": best_validation_loss,
                "best_validation_pr_auc": best_validation_pr_auc,
                "best_validation_metrics": best_results,
                "total_training_seconds": total_training_seconds,
                "history": history,
            },
        )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping activated.")
            break

    print("\n" + "=" * 60)
    print(f"TRAINING FINISHED: {language.upper()}")
    print(f"Best validation PR-AUC: {best_validation_pr_auc:.5f}")
    print(f"Best validation loss: {best_validation_loss:.5f}")
    print(f"Total training time: {total_training_seconds:.2f} seconds")
    print(f"Best model: {best_model_path}")
    print(f"Recovery checkpoint: {checkpoint_path}")
    print(f"Vocabulary: {vocabulary_path}")
    print(f"History: {history_path}")
    print(f"Configuration: {config_path}")
    print("=" * 60)

    return {
        "language": language,
        "best_validation_loss": best_validation_loss,
        "best_validation_pr_auc": best_validation_pr_auc,
        "best_validation_metrics": best_results,
        "total_training_seconds": total_training_seconds,
        "best_model_path": str(best_model_path),
        "recovery_checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train IntelliReview BiLSTM + Attention models."
    )

    parser.add_argument(
        "--language",
        choices=["cpp", "python"],
        default="cpp",
        help="Select one language model to train.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest recovery checkpoint.",
    )

    args = parser.parse_args()

    result = train_neural_model(
        args.language,
        resume=args.resume,
    )

    print("\nNEURAL TRAINING SUMMARY")
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
