"""llama-cpp-python backend with multi-GPU tensor splitting."""

import time
from collections.abc import Iterator
from pathlib import Path

from rich.console import Console

from src.backends.base import InferenceBackend

console = Console()


class LlamaCppBackend(InferenceBackend):
    """Inference backend using llama-cpp-python with CUDA tensor splitting.

    This is the primary backend. It uses GGUF quantized models and distributes
    weight tensors across multiple GPUs using the tensor_split parameter.
    """

    def __init__(self):
        self._model = None
        self._model_path: Path | None = None
        self._load_time: float = 0

    def load_model(
        self,
        model_path: Path,
        gpu_split: list[float],
        n_ctx: int = 4096,
        n_batch: int = 512,
        flash_attn: bool = True,
        **kwargs,
    ) -> None:
        """Load a GGUF model split across GPUs.

        Args:
            model_path: Path to the .gguf file.
            gpu_split: List of float ratios (e.g., [0.5, 0.5]) for tensor distribution.
            n_ctx: Context window size. Larger = more VRAM for KV cache.
            n_batch: Batch size for prompt processing.
            flash_attn: Use Flash Attention (recommended for Ada GPUs).
        """
        from llama_cpp import Llama

        console.print(f"[yellow]Loading model: {model_path.name}[/yellow]")
        console.print(f"[dim]  Tensor split: {gpu_split}[/dim]")
        console.print(f"[dim]  Context: {n_ctx} tokens | Batch: {n_batch} | Flash Attn: {flash_attn}[/dim]")
        console.print("[dim]  Offloading all layers to GPU...[/dim]")

        start = time.time()

        try:
            self._model = Llama(
                model_path=str(model_path),
                n_gpu_layers=-1,  # Offload ALL layers to GPU
                tensor_split=gpu_split,
                main_gpu=0,
                n_ctx=n_ctx,
                n_batch=n_batch,
                flash_attn=flash_attn,
                verbose=True,
            )
        except Exception as e:
            error_msg = str(e).lower()
            if "cuda" in error_msg and ("out of memory" in error_msg or "alloc" in error_msg):
                raise RuntimeError(
                    f"CUDA out of memory while loading model. Suggestions:\n"
                    f"  1. Reduce context length (current: {n_ctx})\n"
                    f"  2. Use a smaller quantization (Q4 instead of Q5)\n"
                    f"  3. Close other GPU applications\n"
                    f"Original error: {e}"
                ) from e
            raise

        self._load_time = time.time() - start
        self._model_path = model_path

        console.print(f"[green]Model loaded in {self._load_time:.1f}s[/green]")

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        stream: bool = True,
    ) -> Iterator[str]:
        """Generate a streaming chat response.

        Args:
            messages: List of {"role": ..., "content": ...} dicts.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0 = greedy).
            top_p: Nucleus sampling threshold.
            repeat_penalty: Penalty for repeating tokens.
            stream: Whether to stream tokens.

        Yields:
            Token strings one at a time.
        """
        if self._model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        try:
            response = self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                repeat_penalty=repeat_penalty,
                stream=stream,
            )

            if stream:
                for chunk in response:
                    choices = chunk.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield content
            else:
                content = response["choices"][0]["message"]["content"]
                yield content

        except Exception as e:
            error_msg = str(e).lower()
            if "cuda" in error_msg and "out of memory" in error_msg:
                yield "\n\n[CUDA OOM: Context too long. Use /clear to reset conversation.]"
            else:
                raise

    def unload_model(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_path = None
            # Force CUDA memory cleanup
            try:
                import gc
                gc.collect()
            except Exception:
                pass
            console.print("[yellow]Model unloaded.[/yellow]")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_name(self) -> str:
        if self._model_path:
            return self._model_path.stem
        return "none"

    @property
    def load_time(self) -> float:
        return self._load_time
