
import json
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
    )


def run_epoch(model, loader, criterion, optimizer, device):
    """Run one training or validation epoch."""

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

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
                    max_norm=1.0,
                )

                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        probabilities = torch.sigmoid(logits)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_probabilities.extend(
            probabilities.detach().cpu().numpy().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    return (
        average_loss,
        np.array(all_labels, dtype=np.int64),
        np.array(all_probabilities, dtype=np.float64),
    )


def train_neural_model(language: str) -> dict:
    """Train and validate one language-specific BiLSTM model."""

    set_reproducibility(CONFIG.random_seed)

    device = get_device()

    print(f"\n{'=' * 55}")
    print(f"NEURAL TRAINING: {language.upper()}")
    print(f"Device: {device}")
    print(f"{'=' * 55}")

    train_df = load_dataset(
        language, "train"
    ).dataframe

    validation_df = load_dataset(
        language, "validation"
    ).dataframe

    # Vocabulary is built only from training source code.
    vocabulary = CodeVocabulary(
        max_size=50000,
        min_frequency=2,
    )

    print("\nBuilding training vocabulary...")

    vocabulary.build(
        train_df["code"].tolist()
    )

    print(f"Vocabulary size: {len(vocabulary)}")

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

    # Calculate positive class weight from training labels only.
    label_counts = train_df["label"].value_counts()

    negatives = int(label_counts.get(0, 0))
    positives = int(label_counts.get(1, 0))

    if positives == 0 or negatives == 0:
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
            [positive_weight],
            dtype=torch.float32,
            device=device,
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG.learning_rate,
        weight_decay=1e-4,
    )

    model_directory = CONFIG.model_dir / "neural"
    results_directory = CONFIG.results_dir / "neural"

    model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        model_directory / f"{language}_bilstm_attention.pt"
    )

    vocabulary_path = (
        model_directory / f"{language}_vocabulary.json"
    )

    history_path = (
        results_directory / f"{language}_history.json"
    )

    best_validation_loss = float("inf")
    best_results = None
    patience_counter = 0
    history = []

    start_time = time.time()

    for epoch in range(1, CONFIG.epochs + 1):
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

        epoch_results = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "validation_metrics": metrics,
            "epoch_seconds": time.time() - epoch_start,
        }

        history.append(epoch_results)

        print(f"\nEpoch {epoch}/{CONFIG.epochs}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation loss: {validation_loss:.4f}")
        print(f"Validation F1: {metrics['f1']:.4f}")
        print(f"Validation PR-AUC: {metrics['pr_auc']:.4f}")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_results = metrics
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_parameters": model_parameters,
                    "language": language,
                    "random_seed": CONFIG.random_seed,
                    "best_epoch": epoch,
                    "validation_loss": validation_loss,
                    "positive_weight": positive_weight,
                },
                checkpoint_path,
            )

            with vocabulary_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    vocabulary.to_dict(),
                    file,
                    ensure_ascii=False,
                )

            print("Best checkpoint saved.")

        else:
            patience_counter += 1
            print(
                f"No validation loss improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        if patience_counter >= PATIENCE:
            print("\nEarly stopping activated.")
            break

    total_training_time = time.time() - start_time

    final_history = {
        "language": language,
        "device": str(device),
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "vocabulary_size": len(vocabulary),
        "positive_weight": positive_weight,
        "best_validation_loss": best_validation_loss,
        "best_validation_metrics": best_results,
        "total_training_seconds": total_training_time,
        "history": history,
    }

    with history_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            final_history,
            file,
            indent=4,
        )

    print(f"\nTraining time: {total_training_time:.2f} seconds")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Vocabulary: {vocabulary_path}")
    print(f"Training history: {history_path}")

    return final_history


def main():
    all_results = {}

    for language in ("cpp", "python"):
        all_results[language] = train_neural_model(language)

    print("\nNEURAL TRAINING COMPLETED")

    print(
        json.dumps(
            {
                language: result["best_validation_metrics"]
                for language, result in all_results.items()
            },
            indent=4,
        )
    )


if __name__ == "__main__":
    main()
