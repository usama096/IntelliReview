
import json
import torch
import numpy as np

from training.dataset_loader import load_dataset
from training.neural_model import (
    BiLSTMAttention,
    CodeVocabulary,
)
from training.neural_trainer import (
    CodeDataset,
    create_loader,
    get_artifact_directories,
)
from utils.metrics import calculate_metrics


def main():

    # --------------------------------------------------
    # 1. Device and artifact paths
    # --------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model_dir, output_dir = get_artifact_directories()

    checkpoint_path = model_dir / "python_best.pt"
    vocabulary_path = model_dir / "python_vocabulary.json"

    print("Evaluation device:", device)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Python checkpoint not found: {checkpoint_path}"
        )

    if not vocabulary_path.is_file():
        raise FileNotFoundError(
            f"Python vocabulary not found: {vocabulary_path}"
        )

    # --------------------------------------------------
    # 2. Load vocabulary
    # --------------------------------------------------

    with vocabulary_path.open("r", encoding="utf-8") as file:
        vocabulary = CodeVocabulary.from_dict(
            json.load(file)
        )

    # --------------------------------------------------
    # 3. Load trained model checkpoint
    # --------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model = BiLSTMAttention(
        **checkpoint["model_parameters"]
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Python best checkpoint loaded successfully.")

    # --------------------------------------------------
    # 4. Load official test dataset
    # --------------------------------------------------

    test_info = load_dataset("python", "test")
    test_df = test_info.dataframe

    print("\nTest samples:", len(test_df))

    print("\nTest label distribution:")
    print(test_df["label"].value_counts().sort_index())

    # --------------------------------------------------
    # 5. Create CodeDataset and DataLoader
    # --------------------------------------------------

    test_dataset = CodeDataset(
        test_df,
        vocabulary,
    )

    test_loader = create_loader(
        test_dataset,
        shuffle=False,
    )

    # --------------------------------------------------
    # 6. Run inference
    # --------------------------------------------------

    all_labels = []
    all_probabilities = []

    print("\nEvaluating Python test dataset...")

    with torch.inference_mode():

        for token_ids, lengths, labels in test_loader:

            token_ids = token_ids.to(
                device,
                non_blocking=True,
            )

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):

                logits, _ = model(
                    token_ids,
                    lengths,
                )

            probabilities = torch.sigmoid(
                logits.float()
            )

            all_labels.extend(
                labels.cpu().numpy().tolist()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

    # --------------------------------------------------
    # 7. Calculate evaluation metrics
    # --------------------------------------------------

    y_true = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    y_probability = np.asarray(
        all_probabilities,
        dtype=np.float64,
    )

    threshold = 0.5

    y_pred = (
        y_probability >= threshold
    ).astype(int)

    metrics = calculate_metrics(
        y_true,
        y_pred,
        y_probability,
    )

    # --------------------------------------------------
    # 8. Prepare results
    # --------------------------------------------------

    results = {
        "language": "python",
        "model": "BiLSTM + Attention",
        "test_samples": int(len(y_true)),
        "checkpoint": str(checkpoint_path),
        "best_validation_epoch": checkpoint.get("best_epoch"),
        "decision_threshold": threshold,
        "test_metrics": metrics,
    }

    # --------------------------------------------------
    # 9. Save results
    # --------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_path = output_dir / "python_test_metrics.json"

    with result_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # 10. Display final results
    # --------------------------------------------------

    print("\n" + "=" * 55)
    print("PYTHON FINAL TEST RESULTS")
    print("=" * 55)

    print(json.dumps(results, indent=4))

    print("\nResults saved successfully:")
    print(result_path)

    print("\nPython neural model evaluation completed.")


if __name__ == "__main__":
    main()
