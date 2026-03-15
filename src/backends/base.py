"""Abstract base class for inference backends."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path


class InferenceBackend(ABC):
    """Base class that all inference backends must implement."""

    @abstractmethod
    def load_model(
        self,
        model_path: Path,
        gpu_split: list[float],
        n_ctx: int = 4096,
        n_batch: int = 512,
        flash_attn: bool = True,
        **kwargs,
    ) -> None:
        """Load a model with the given GPU split ratios."""
        ...

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        stream: bool = True,
    ) -> Iterator[str]:
        """Generate a chat response. Yields token strings when streaming."""
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Unload the model and free GPU memory."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether a model is currently loaded."""
        ...
