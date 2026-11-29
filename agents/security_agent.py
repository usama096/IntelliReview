
"""
IntelliReview - Security Agent

Performs language-specific binary vulnerability classification using:
1. TF-IDF + Logistic Regression (primary classifier).
2. BiLSTM + Attention (secondary classifier).

The agent reports model predictions and their confidence scores.
It does not claim to identify a specific CWE, vulnerable line, or
root cause because the trained models perform code-level binary
classification rather than vulnerability localization.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import torch

from config.training_config import PROJECT_ROOT
from training.neural_model import BiLSTMAttention, CodeVocabulary


SUPPORTED_LANGUAGES = {"cpp", "python"}


@dataclass(frozen=True)
class ModelPrediction:
    model_name: str
    predicted_label: int
    vulnerability_probability: float
    confidence: float


@dataclass(frozen=True)
class SecurityFinding:
    agent: str
    language: str
    status: str
    primary_prediction: ModelPrediction | None
    secondary_prediction: ModelPrediction | None
    agreement: bool | None
    message: str
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SecurityAgent:
    """
    Language-aware security classification agent.

    The baseline classifier is the primary prediction source.
    The neural model provides an independent secondary prediction.
    """

    def __init__(
        self,
        model_root: Path | str | None = None,
        device: str = "cpu",
        cpp_max_length: int = 256,
        python_max_length: int = 256,
    ) -> None:
        self.project_root = Path(PROJECT_ROOT)
        self.model_root = (
            Path(model_root)
            if model_root is not None
            else self.project_root / "models"
        )

        self.device = torch.device(device)

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but it is not available."
            )

        self.max_lengths = {
            "cpp": cpp_max_length,
            "python": python_max_length,
        }

        if any(length < 1 for length in self.max_lengths.values()):
            raise ValueError("Maximum sequence lengths must be positive.")

        self._baseline_models: dict[str, Any] = {}
        self._neural_models: dict[str, BiLSTMAttention] = {}
        self._vocabularies: dict[str, CodeVocabulary] = {}

        self._load_models()

    def _load_models(self) -> None:
        """Load all four language-specific trained classifiers."""

        for language in sorted(SUPPORTED_LANGUAGES):
            self._load_baseline(language)
            self._load_neural(language)

    def _load_baseline(self, language: str) -> None:
        path = (
            self.model_root
            / "baseline"
            / f"{language}_baseline.joblib"
        )

        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {language} baseline model: {path}"
            )

        self._baseline_models[language] = joblib.load(path)

    def _load_neural(self, language: str) -> None:
        neural_directory = self.model_root / "neural"

        checkpoint_path = neural_directory / f"{language}_best.pt"
        vocabulary_path = (
            neural_directory / f"{language}_vocabulary.json"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing {language} neural checkpoint: {checkpoint_path}"
            )

        if not vocabulary_path.is_file():
            raise FileNotFoundError(
                f"Missing {language} vocabulary: {vocabulary_path}"
            )

        with vocabulary_path.open("r", encoding="utf-8") as file:
            vocabulary_data = json.load(file)

        vocabulary = CodeVocabulary.from_dict(vocabulary_data)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )

        checkpoint_language = checkpoint.get("language")

        if checkpoint_language != language:
            raise ValueError(
                f"Checkpoint language mismatch: expected {language}, "
                f"received {checkpoint_language!r}."
            )

        parameters = checkpoint.get("model_parameters")

        if not isinstance(parameters, dict):
            raise ValueError(
                f"Missing model parameters in {checkpoint_path}."
            )

        if parameters.get("vocab_size") != len(vocabulary):
            raise ValueError(
                f"Vocabulary size mismatch for {language}: "
                f"checkpoint expects {parameters.get('vocab_size')}, "
                f"loaded vocabulary contains {len(vocabulary)}."
            )

        model = BiLSTMAttention(**parameters).to(self.device)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        self._vocabularies[language] = vocabulary
        self._neural_models[language] = model

    @staticmethod
    def _validate_input(code: str, language: str) -> str:
        language = language.lower().strip()

        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                "Unsupported language. Use 'cpp' or 'python'."
            )

        if not isinstance(code, str):
            raise TypeError("Source code must be provided as a string.")

        if not code.strip():
            raise ValueError("Source code cannot be empty.")

        return language

    @staticmethod
    def _extract_positive_probability(model: Any, code: str) -> float:
        """Return the probability associated with class label 1."""

        if not hasattr(model, "predict_proba"):
            raise TypeError(
                "The loaded baseline model does not support predict_proba."
            )

        probabilities = model.predict_proba([code])

        classes = getattr(model, "classes_", None)

        if classes is None:
            raise ValueError(
                "The baseline model does not expose its class labels."
            )

        positive_indices = [
            index
            for index, label in enumerate(classes)
            if int(label) == 1
        ]

        if len(positive_indices) != 1:
            raise ValueError(
                "The baseline model must expose exactly one positive class."
            )

        probability = float(probabilities[0][positive_indices[0]])

        if not 0.0 <= probability <= 1.0:
            raise ValueError("Invalid baseline probability returned.")

        return probability

    def _predict_baseline(
        self,
        code: str,
        language: str,
    ) -> ModelPrediction:
        model = self._baseline_models[language]

        probability = self._extract_positive_probability(model, code)

        return ModelPrediction(
            model_name="TF-IDF + Logistic Regression",
            predicted_label=int(probability >= 0.5),
            vulnerability_probability=probability,
            confidence=max(probability, 1.0 - probability),
        )

    @torch.inference_mode()
    def _predict_neural(
        self,
        code: str,
        language: str,
    ) -> ModelPrediction:
        vocabulary = self._vocabularies[language]
        model = self._neural_models[language]

        encoded = vocabulary.encode(
            code,
            max_length=self.max_lengths[language],
        )

        token_ids = torch.tensor(
            [encoded],
            dtype=torch.long,
            device=self.device,
        )

        lengths = torch.tensor(
            [len(encoded)],
            dtype=torch.long,
        )

        logits, _attention_weights = model(token_ids, lengths)

        probability = float(torch.sigmoid(logits).item())

        return ModelPrediction(
            model_name="BiLSTM + Attention",
            predicted_label=int(probability >= 0.5),
            vulnerability_probability=probability,
            confidence=max(probability, 1.0 - probability),
        )

    def analyze(self, code: str, language: str) -> SecurityFinding:
        """
        Analyze one source-code sample.

        The baseline model determines the primary classification.
        The neural prediction is reported independently.
        """

        language = self._validate_input(code, language)

        primary = self._predict_baseline(code, language)
        secondary = self._predict_neural(code, language)

        agreement = (
            primary.predicted_label == secondary.predicted_label
        )

        if primary.predicted_label == 1:
            status = "potentially_vulnerable"
            message = (
                "The primary classifier predicts that this source-code "
                "sample belongs to the vulnerable class."
            )
        else:
            status = "no_vulnerability_detected"
            message = (
                "The primary classifier predicts that this source-code "
                "sample belongs to the non-vulnerable class. This does "
                "not guarantee that the code is secure."
            )

        if not agreement:
            message += (
                " The neural model disagrees with the primary classifier; "
                "manual review is recommended."
            )

        limitations = (
            "Predictions are based on binary vulnerability classification.",
            "The models do not identify a specific CWE or vulnerability type.",
            "The models do not provide verified vulnerable line numbers.",
            "A non-vulnerable prediction does not establish code safety.",
            "The neural sequence-length settings are inference parameters "
            "and must be checked against the original training experiment "
            "before treating its probability as directly comparable.",
        )

        return SecurityFinding(
            agent="Security Agent",
            language=language,
            status=status,
            primary_prediction=primary,
            secondary_prediction=secondary,
            agreement=agreement,
            message=message,
            limitations=limitations,
        )

    def analyze_file(
        self,
        file_path: str | Path,
        language: str,
    ) -> SecurityFinding:
        """Read and analyze a source-code file."""

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"Source file not found: {path}")

        code = path.read_text(encoding="utf-8", errors="replace")

        return self.analyze(code, language)
    