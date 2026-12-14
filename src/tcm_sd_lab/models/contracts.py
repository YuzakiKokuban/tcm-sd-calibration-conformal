from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from numpy.typing import NDArray


@dataclass(frozen=True)
class LocalClassifierSpec:
    checkpoint: Path
    labels: tuple[str, ...]
    local_files_only: bool = True


class TextClassifier(Protocol):
    """Future local BERT and Qwen LoRA adapters return columns in spec.labels order."""

    spec: LocalClassifierSpec

    def logits(self, inputs: Sequence[str]) -> NDArray: ...


class GenerativeRanker(Protocol):
    """An explicit failure (None) occupies the same row as its input."""

    spec: LocalClassifierSpec

    def rank(self, inputs: Sequence[str]) -> Sequence[tuple[int, ...] | None]: ...
