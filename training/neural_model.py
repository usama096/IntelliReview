
import re
from collections import Counter

import torch
import torch.nn as nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
)


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"

TOKEN_PATTERN = re.compile(
    r"[A-Za-z_]\w*"
    r"|\d+(?:\.\d+)?"
    r"|==|!=|<=|>=|->|::|&&|\|\|"
    r"|\+\+|--|\+=|-=|\*=|/="
    r"|[^\s]"
)


def tokenize_code(code: str) -> list[str]:
    """
    Tokenize source code while retaining common programming
    operators, identifiers, numbers, and punctuation.
    """
    return TOKEN_PATTERN.findall(str(code))


class CodeVocabulary:
    """
    Vocabulary built exclusively from training source code.
    """

    def __init__(
        self,
        max_size: int = 50_000,
        min_frequency: int = 2,
    ):
        if max_size < 2:
            raise ValueError("Vocabulary size must be at least 2.")

        self.max_size = max_size
        self.min_frequency = min_frequency

        self.token_to_id = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
        }

    def build(self, code_samples) -> None:
        """
        Build vocabulary from an iterable of source-code strings.

        The iterable is consumed directly to avoid creating an
        additional full-size list of source-code references.
        """
        counter = Counter()

        for code in code_samples:
            counter.update(tokenize_code(code))

        available_tokens = [
            token
            for token, frequency in counter.most_common()
            if frequency >= self.min_frequency
        ]

        available_tokens = available_tokens[: self.max_size - 2]

        self.token_to_id = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
        }

        for token in available_tokens:
            if token not in self.token_to_id:
                self.token_to_id[token] = len(self.token_to_id)

    def encode(
        self,
        code: str,
        max_length: int = 256,
    ) -> list[int]:
        tokens = tokenize_code(code)[:max_length]

        encoded = [
            self.token_to_id.get(token, 1)
            for token in tokens
        ]

        return encoded if encoded else [1]

    def __len__(self) -> int:
        return len(self.token_to_id)

    def to_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "min_frequency": self.min_frequency,
            "token_to_id": self.token_to_id,
        }

    @classmethod
    def from_dict(cls, data: dict):
        vocabulary = cls(
            max_size=data["max_size"],
            min_frequency=data["min_frequency"],
        )

        vocabulary.token_to_id = data["token_to_id"]

        return vocabulary


class AttentionLayer(nn.Module):
    """
    Additive attention over BiLSTM hidden states.
    """

    def __init__(self, input_dim: int):
        super().__init__()

        self.projection = nn.Linear(
            input_dim,
            input_dim,
        )

        self.score = nn.Linear(
            input_dim,
            1,
            bias=False,
        )

    def forward(self, sequence_output, mask):
        scores = self.score(
            torch.tanh(
                self.projection(sequence_output)
            )
        ).squeeze(-1)

        scores = scores.masked_fill(
            ~mask,
            torch.finfo(scores.dtype).min,
        )

        weights = torch.softmax(scores, dim=1)

        context = torch.sum(
            sequence_output * weights.unsqueeze(-1),
            dim=1,
        )

        return context, weights


class BiLSTMAttention(nn.Module):
    """
    Bidirectional LSTM with additive attention for binary
    source-code vulnerability classification.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        num_layers: int = 1,
    ):
        super().__init__()

        if vocab_size < 2:
            raise ValueError("Vocabulary must contain at least 2 tokens.")

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1.")

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        output_dim = hidden_dim * 2

        self.attention = AttentionLayer(output_dim)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, token_ids, lengths):
        """
        Args:
            token_ids: Padded token ID tensor [batch, sequence].
            lengths: Actual sequence lengths [batch].

        Returns:
            logits: Raw classification scores [batch].
            attention_weights: Attention distribution [batch, sequence].
        """
        mask = token_ids.ne(0)

        embedded = self.embedding(token_ids)

        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, _ = self.lstm(packed)

        sequence_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=token_ids.size(1),
        )

        context, attention_weights = self.attention(
            sequence_output,
            mask,
        )

        logits = self.classifier(context).squeeze(-1)

        return logits, attention_weights
