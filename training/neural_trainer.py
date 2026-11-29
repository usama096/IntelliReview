
import argparse
import json
import os
import random
import time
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
from training.reproducibility import (
    set_reproducibility,
    get_device,
)
from utils.metrics import calculate_metrics


MAX_SEQUENCE_LENGTH = 512
PATIENCE = 3
MIN_DELTA = 1e-4
GRADIENT_CLIP = 1.0


def get_artifact_directories():
    """
    Use a persistent artifact directory when configured.

    In Colab, set INTELLIREVIEW_ARTIFACT_DIR to a Google Drive
    directory so checkpoints survive runtime disconnections.
    """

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
    """Save checkpoints using a temporary file."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    torch.save(state, temporary_path)
    temporary_path.replace(path)


def save_json(path: Path, data: dict) -> None:
    """Write JSON safely using a temporary file."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    temporary_path.replace(path)


class CodeDataset(Dataset):
    """Convert source-code samples into token ID sequences."""

    def __init__(self, dataframe, vocabulary):
        self.codes = dataframe["code"].tolist()
        self.labels = dataframe["label"].tolist()
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, index):
        token_ids = self.vocabulary.encode(
            self.codes[index],
            max_length=MAX_SEQUENCE_LENGTH,
        )

        return (
            torch.tensor(token_ids, dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.float32),
        )


def collate_batch(batch):
    """Pad sequences within each batch."""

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

    labels = torch.stack(labels)

    return padded_sequences, lengths, labels


def create_loader(dataframe, vocabulary, shuffle):
    dataset = CodeDataset(dataframe, vocabulary)

    return DataLoader(
        dataset,
        batch_size=CONFIG.batch_size,
        shuffle=shuffle,
        num_workers=CONFIG.num_workers,
        collate_fn=collate_batch,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=CONFIG.num_workers > 0,
    )


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp,
):
    """
    Run one training or validation epoch.

    Mixed precision is enabled only on CUDA.
    """

    training = optimizer is not None

    model.train() if training else model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    for token_ids, lengths, labels in loader:
        token_ids = token_ids.to(
            device,
            non_blocking=True,
        )

        labels = labels.to(
            device,
            non_blocking=True,
        )

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits, _ = model(token_ids, lengths)
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=GRADIENT_CLIP,
                )

                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.detach().item() * labels.size(0)

        probabilities = torch.sigmoid(logits.float())

        all_labels.extend(
            labels.detach().cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities.detach().cpu().numpy().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    return (
        average_loss,
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_probabilities, dtype=np.float64),
    )


def restore_random_states(checkpoint):
    """Restore random states when resuming an experiment."""

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])

    if (
        torch.cuda.is_available()
        and checkpoint.get("cuda_rng_states") is not None
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_states"]
        )


def get_random_states():
    """Capture random states for checkpoint recovery."""

    return {
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def load_or_build_vocabulary(
    language,
    train_df,
    vocabulary_path,
    resume,
):
    """Load the saved vocabulary when resuming; otherwise build it."""

    if resume and vocabulary_path.exists():
        with vocabulary_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            vocabulary = CodeVocabulary.from_dict(
                json.load(file)
            )

        print("Restored saved training vocabulary.")
        return vocabulary

    vocabulary = CodeVocabulary(
        max_size=50000,
        min_frequency=2,
    )

    print("Building vocabulary from training data only...")

    vocabulary.build(
        train_df["code"].tolist()
    )

    save_json(
        vocabulary_path,
        vocabulary.to_dict(),
    )

    print(f"Vocabulary size: {len(vocabulary)}")

    return vocabulary


def train_neural_model(language: str, resume: bool = False) -> dict:
    """Train one language-specific BiLSTM + Attention model."""

    if language not in {"cpp", "python"}:
        raise ValueError("Language must be 'cpp' or 'python'.")

    set_reproducibility(CONFIG.random_seed)

    device = get_device()
    use_amp = device.type == "cuda"

    model_directory, results_directory = (
        get_artifact_directories()
    )

    checkpoint_path = (
        model_directory / f"{language}_latest.pt"
    )

    best_model_path = (
        model_directory / f"{language}_best.pt"
    )

    vocabulary_path = (
        model_directory / f"{language}_vocabulary.json"
    )

    history_path = (
        results_directory / f"{language}_history.json"
    )

    config_path = (
        results_directory / f"{language}_experiment_config.json"
    )

    print("\n" + "=" * 60)
    print(f"INTELLIREVIEW NEURAL TRAINING: {language.upper()}")
    print(f"Device: {device}")
    print(f"Mixed precision: {use_amp}")
    print("=" * 60)

    train_df = load_dataset(
        language,
        "train",
    ).dataframe

    validation_df = load_dataset(
        language,
        "validation",
    ).dataframe

    vocabulary = load_or_build_vocabulary(
        language,
        train_df,
        vocabulary_path,
        resume,
    )

    train_loader = create_loader(
        train_df,
        vocabulary,
        shuffle=True,
    )

    validation_loader = create_loader(
        validation_df,
        vocabulary,
        shuffle=False,
    )

    label_counts = train_df["label"].value_counts()

    negatives = int(label_counts.get(0, 0))
    positives = int(label_counts.get(1, 0))

    if negatives == 0 or positives == 0:
        raise ValueError(
            "Training data must contain both label classes."
        )

    positive_weight = negatives / positives

    model_parameters = {
        "vocab_size": len(vocabulary),
        "embedding_dim": CONFIG.embedding_dim,
        "hidden_dim": CONFIG.hidden_dim,
        "dropout": CONFIG.dropout,
        "num_layers": 2,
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

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp,
    )

    start_epoch = 1
    best_validation_loss = float("inf")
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

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = checkpoint["epoch"] + 1
        best_validation_loss = checkpoint["best_validation_loss"]
        patience_counter = checkpoint["patience_counter"]
        best_results = checkpoint["best_results"]
        history = checkpoint["history"]
        total_training_seconds = checkpoint[
            "total_training_seconds"
        ]

        restore_random_states(checkpoint)

        print(f"Resuming from epoch {start_epoch}.")

    experiment_config = {
        "language": language,
        "random_seed": CONFIG.random_seed,
        "device": str(device),
        "mixed_precision": use_amp,
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "vocabulary_size": len(vocabulary),
        "model_parameters": model_parameters,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "batch_size": CONFIG.batch_size,
        "learning_rate": CONFIG.learning_rate,
        "maximum_epochs": CONFIG.epochs,
        "early_stopping_patience": PATIENCE,
        "positive_class_weight": positive_weight,
        "selection_metric": "validation_loss",
    }

    save_json(config_path, experiment_config)

    for epoch in range(start_epoch, CONFIG.epochs + 1):
        epoch_start = time.time()

        train_loss, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            use_amp,
        )

        validation_loss, y_true, y_probability = run_epoch(
            model,
            validation_loader,
            criterion,
            None,
            scaler,
            device,
            use_amp,
        )

        y_predictions = (
            y_probability >= 0.5
        ).astype(int)

        metrics = calculate_metrics(
            y_true,
            y_predictions,
            y_probability,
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
        print(f"Validation PR-AUC: {metrics['pr_auc']:.5f}")
        print(
            f"Learning rate: "
            f"{optimizer.param_groups[0]['lr']:.7f}"
        )
        print(f"Epoch time: {epoch_seconds:.2f} seconds")

        improved = (
            validation_loss
            < best_validation_loss - MIN_DELTA
        )

        if improved:
            best_validation_loss = validation_loss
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
                    "validation_metrics": best_results,
                    "random_seed": CONFIG.random_seed,
                },
            )

            print("Best model checkpoint saved.")

        else:
            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        recovery_state = {
            "language": language,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "model_parameters": model_parameters,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_validation_loss": best_validation_loss,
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

        save_json(
            history_path,
            {
                **experiment_config,
                "best_epoch": (
                    min(
                        history,
                        key=lambda item: item["validation_loss"],
                    )["epoch"]
                    if history else None
                ),
                "best_validation_loss": best_validation_loss,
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
        choices=["cpp", "python", "all"],
        default="all",
        help="Select which language model to train.",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest recovery checkpoint.",
    )

    args = parser.parse_args()

    languages = (
        ["cpp", "python"]
        if args.language == "all"
        else [args.language]
    )

    results = {}

    for language in languages:
        results[language] = train_neural_model(
            language,
            resume=args.resume,
        )

    print("\nNEURAL TRAINING SUMMARY")
    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()
