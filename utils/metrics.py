from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(
    y_true,
    y_pred,
    y_probability=None
) -> dict:
    """
    Calculate classification metrics.

    Positive class:
        1 = Vulnerable
        0 = Non-vulnerable
    """

    results = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist(),
    }

    if y_probability is not None:
        if len(set(y_true)) == 2:
            results["roc_auc"] = float(
                roc_auc_score(y_true, y_probability)
            )

            results["pr_auc"] = float(
                average_precision_score(
                    y_true,
                    y_probability
                )
            )
        else:
            results["roc_auc"] = None
            results["pr_auc"] = None

    return results


def print_metrics(results: dict) -> None:
    print("\nClassification Results")
    print("-" * 35)

    for metric, value in results.items():
        print(f"{metric}: {value}")