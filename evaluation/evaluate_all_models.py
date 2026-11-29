
"""
IntelliReview - Unified Model Evaluation

Evaluates the four existing vulnerability classifiers on their
official test datasets without retraining or modifying model files.

Models:
    - C/C++ TF-IDF + Logistic Regression
    - C/C++ BiLSTM + Attention
    - Python TF-IDF + Logistic Regression
    - Python BiLSTM + Attention

Positive class:
    1 = Vulnerable
    0 = Non-vulnerable
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from training.neural_model import BiLSTMAttention, CodeVocabulary


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATHS = {
    "cpp": PROJECT_ROOT / "data" / "splits" / "cpp" / "test.csv",
    "python": (
        PROJECT_ROOT / "data" / "splits" / "python" / "test_official.csv"
    ),
}

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "model_evaluation"

THRESHOLD = 0.5
BATCH_SIZE = 8

LANGUAGE_CONFIGS = {
    "cpp": {
        "max_sequence_length": 512,
    },
    "python": {
        "max_sequence_length": 256,
    },
}


def load_test_dataset(language: str) -> tuple[list[str], np.ndarray]:
    path = DATASET_PATHS[language]

    if not path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {path}")

    dataframe = pd.read_csv(path, low_memory=False)

    required_columns = {"code", "label"}

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {path}: {sorted(missing)}"
        )

    if dataframe.empty:
        raise ValueError(f"Test dataset is empty: {path}")

    if dataframe["code"].isna().any():
        raise ValueError("Test dataset contains missing source code.")

    if dataframe["label"].isna().any():
        raise ValueError("Test dataset contains missing labels.")

    labels = pd.to_numeric(
        dataframe["label"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be binary: 0 or 1.")

    code_samples = dataframe["code"].astype(str).tolist()

    if any(not code.strip() for code in code_samples):
        raise ValueError("Test dataset contains empty source code.")

    return code_samples, labels


def calculate_evaluation_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:

    predictions = (probabilities >= THRESHOLD).astype(np.int64)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    results = {
        "test_samples": int(len(y_true)),
        "decision_threshold": THRESHOLD,
        "label_distribution": {
            "non_vulnerable": int(np.sum(y_true == 0)),
            "vulnerable": int(np.sum(y_true == 1)),
        },
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": matrix.tolist(),
    }

    if len(np.unique(y_true)) == 2:
        results["roc_auc"] = float(
            roc_auc_score(y_true, probabilities)
        )
        results["pr_auc"] = float(
            average_precision_score(y_true, probabilities)
        )
    else:
        results["roc_auc"] = None
        results["pr_auc"] = None

    return results


def load_baseline(language: str):
    path = MODEL_DIR / "baseline" / f"{language}_baseline.joblib"

    if not path.is_file():
        raise FileNotFoundError(f"Baseline model not found: {path}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = joblib.load(path)

    version_warnings = [
        str(item.message)
        for item in caught
        if "InconsistentVersionWarning" in str(item.category)
    ]

    if version_warnings:
        raise RuntimeError(
            "Baseline model version compatibility warning: "
            + "; ".join(version_warnings)
        )

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"Baseline model does not support predict_proba: {path}"
        )

    return model


def evaluate_baseline(
    language: str,
    code_samples: list[str],
) -> np.ndarray:

    model = load_baseline(language)

    probabilities = model.predict_proba(code_samples)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Positive class 1 is missing from {language} baseline model."
        )

    positive_index = classes.index(1)

    return np.asarray(
        probabilities[:, positive_index],
        dtype=np.float64,
    )


def load_neural_model(
    language: str,
    device: torch.device,
):
    neural_dir = MODEL_DIR / "neural"

    checkpoint_path = neural_dir / f"{language}_best.pt"
    vocabulary_path = neural_dir / f"{language}_vocabulary.json"

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Neural checkpoint not found: {checkpoint_path}"
        )

    if not vocabulary_path.is_file():
        raise FileNotFoundError(
            f"Vocabulary not found: {vocabulary_path}"
        )

    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary = CodeVocabulary.from_dict(json.load(file))

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if checkpoint.get("language") != language:
        raise ValueError(
            f"Checkpoint language mismatch for {language}."
        )

    parameters = checkpoint.get("model_parameters")

    if not isinstance(parameters, dict):
        raise ValueError("Checkpoint model parameters are missing.")

    if parameters.get("vocab_size") != len(vocabulary):
        raise ValueError(
            f"Vocabulary size mismatch for {language}."
        )

    model = BiLSTMAttention(**parameters).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocabulary, checkpoint


@torch.inference_mode()
def evaluate_neural(
    language: str,
    code_samples: list[str],
    device: torch.device,
) -> tuple[np.ndarray, dict]:

    model, vocabulary, checkpoint = load_neural_model(
        language,
        device,
    )

    max_length = LANGUAGE_CONFIGS[language]["max_sequence_length"]

    probabilities = []

    for start in range(0, len(code_samples), BATCH_SIZE):
        batch = code_samples[start:start + BATCH_SIZE]

        encoded = [
            vocabulary.encode(code, max_length=max_length)
            for code in batch
        ]

        lengths = torch.tensor(
            [len(sequence) for sequence in encoded],
            dtype=torch.long,
        )

        max_batch_length = max(
            max(len(sequence) for sequence in encoded),
            1,
        )

        token_ids = torch.zeros(
            (len(encoded), max_batch_length),
            dtype=torch.long,
        )

        for index, sequence in enumerate(encoded):
            token_ids[index, :len(sequence)] = torch.tensor(
                sequence,
                dtype=torch.long,
            )

        token_ids = token_ids.to(device)

        logits, _ = model(token_ids, lengths)

        batch_probabilities = torch.sigmoid(
            logits.float()
        ).reshape(-1)

        probabilities.extend(
            batch_probabilities.cpu().numpy().tolist()
        )

    metadata = {
        "checkpoint": str(
            MODEL_DIR / "neural" / f"{language}_best.pt"
        ),
        "best_validation_epoch": checkpoint.get("best_epoch"),
        "max_sequence_length": max_length,
    }

    return np.asarray(probabilities, dtype=np.float64), metadata


def save_confusion_matrix(
    language: str,
    model_name: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> None:

    predictions = (probabilities >= THRESHOLD).astype(int)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    figure, axis = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Non-vulnerable", "Vulnerable"],
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    axis.set_title(f"{language.upper()} - {model_name}")

    figure.tight_layout()

    filename = (
        f"{language}_{model_name.lower().replace(' ', '_')}_confusion.png"
    )

    figure.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)


def save_comparison_curves(
    language: str,
    y_true: np.ndarray,
    model_probabilities: dict[str, np.ndarray],
) -> None:

    if len(np.unique(y_true)) != 2:
        warnings.warn(
            f"Skipping ROC/PR curves for {language}: "
            "test data does not contain both classes."
        )
        return

    # ROC curve
    figure, axis = plt.subplots(figsize=(7, 6))

    for model_name, probabilities in model_probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        auc = roc_auc_score(y_true, probabilities)

        axis.plot(
            fpr,
            tpr,
            label=f"{model_name} (AUC={auc:.4f})",
        )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier",
    )

    axis.set_title(f"{language.upper()} ROC Curves")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("True Positive Rate")
    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"{language}_roc_comparison.png",
        dpi=200,
    )
    plt.close(figure)

    # Precision-recall curve
    figure, axis = plt.subplots(figsize=(7, 6))

    for model_name, probabilities in model_probabilities.items():
        precision, recall, _ = precision_recall_curve(
            y_true,
            probabilities,
        )

        auc = average_precision_score(y_true, probabilities)

        axis.plot(
            recall,
            precision,
            label=f"{model_name} (AP={auc:.4f})",
        )

    axis.set_title(f"{language.upper()} Precision-Recall Curves")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.legend()
    axis.grid(alpha=0.3)

    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / f"{language}_pr_comparison.png",
        dpi=200,
    )
    plt.close(figure)


def run_evaluation() -> dict:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("INTELLIREVIEW - UNIFIED MODEL EVALUATION")
    print("=" * 65)
    print("Device:", device)
    print("Scikit-learn:", __import__("sklearn").__version__)

    all_results = {
        "project": "IntelliReview",
        "evaluation_type": "official_test",
        "positive_class": "1 = Vulnerable",
        "decision_threshold": THRESHOLD,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "models": {},
    }

    for language in ("cpp", "python"):

        print(f"\nEvaluating {language.upper()}...")

        code_samples, y_true = load_test_dataset(language)

        print("Test samples:", len(y_true))
        print(
            "Label distribution:",
            {
                "non_vulnerable": int(np.sum(y_true == 0)),
                "vulnerable": int(np.sum(y_true == 1)),
            },
        )

        model_probabilities = {}

        # Baseline model
        baseline_name = "TF-IDF + Logistic Regression"

        baseline_probabilities = evaluate_baseline(
            language,
            code_samples,
        )

        model_probabilities[baseline_name] = baseline_probabilities

        # Neural model
        neural_name = "BiLSTM + Attention"

        neural_probabilities, neural_metadata = evaluate_neural(
            language,
            code_samples,
            device,
        )

        model_probabilities[neural_name] = neural_probabilities

        language_results = {}

        for model_name, probabilities in model_probabilities.items():

            metrics = calculate_evaluation_metrics(
                y_true,
                probabilities,
            )

            model_key = (
                model_name.lower()
                .replace(" + ", "_")
                .replace(" ", "_")
            )

            language_results[model_key] = {
                "model": model_name,
                **metrics,
            }

            save_confusion_matrix(
                language,
                model_name,
                y_true,
                probabilities,
            )

            print(f"\n{model_name}")
            print(json.dumps(metrics, indent=4))

        language_results["bilstm_attention"]["metadata"] = (
            neural_metadata
        )

        save_comparison_curves(
            language,
            y_true,
            model_probabilities,
        )

        all_results["models"][language] = language_results

        language_path = OUTPUT_DIR / f"{language}_test_results.json"

        with language_path.open("w", encoding="utf-8") as file:
            json.dump(language_results, file, indent=4)

    combined_path = OUTPUT_DIR / "all_models_test_results.json"

    with combined_path.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)
    print("Results directory:", OUTPUT_DIR)
    print("Combined report:", combined_path)

    return all_results


if __name__ == "__main__":
    run_evaluation()
