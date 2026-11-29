
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config.training_config import CONFIG
from training.dataset_loader import load_dataset
from training.reproducibility import set_reproducibility
from utils.metrics import calculate_metrics, print_metrics


def train_baseline(language: str) -> dict:
    """
    Train a TF-IDF + Logistic Regression vulnerability classifier.

    Training data is used to fit the vectorizer and classifier.
    Validation data is used only for evaluation.
    Test data is not loaded or used here.
    """

    set_reproducibility(CONFIG.random_seed)

    train_data = load_dataset(language, "train").dataframe
    validation_data = load_dataset(
        language, "validation"
    ).dataframe

    x_train = train_data["code"].tolist()
    y_train = train_data["label"].tolist()

    x_validation = validation_data["code"].tolist()
    y_validation = validation_data["label"].tolist()

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=CONFIG.max_features,
                ngram_range=CONFIG.ngram_range,
                min_df=CONFIG.min_df,
                max_df=CONFIG.max_df,
                sublinear_tf=True,
                token_pattern=r"(?u)\b\w+\b",
                dtype=float,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=CONFIG.random_seed,
                solver="liblinear",
            ),
        ),
    ])

    print(f"\nTraining baseline: {language.upper()}")
    print(f"Training samples: {len(x_train)}")
    print(f"Validation samples: {len(x_validation)}")

    model.fit(x_train, y_train)

    predictions = model.predict(x_validation)
    probabilities = model.predict_proba(x_validation)[:, 1]

    results = calculate_metrics(
        y_validation,
        predictions,
        probabilities,
    )

    print_metrics(results)

    model_directory = CONFIG.model_dir / "baseline"
    results_directory = CONFIG.results_dir / "baseline"

    model_directory.mkdir(parents=True, exist_ok=True)
    results_directory.mkdir(parents=True, exist_ok=True)

    model_path = model_directory / f"{language}_baseline.joblib"
    results_path = results_directory / f"{language}_validation.json"

    joblib.dump(model, model_path)

    with results_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nModel saved: {model_path}")
    print(f"Validation results saved: {results_path}")

    return results


def main():
    all_results = {}

    for language in ("cpp", "python"):
        all_results[language] = train_baseline(language)

    print("\nBASELINE TRAINING COMPLETED")
    print(json.dumps(all_results, indent=4))


if __name__ == "__main__":
    main()
