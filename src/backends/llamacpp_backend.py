"""llama-cpp-python backend with multi-GPU tensor splitting."""

import gc
import time
from collections.abc import Iterator
from pathlib import Path

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from src.backends.base import InferenceBackend

console = Console()


class LlamaCppBackend(InferenceBackend):
    """Inference backend using llama-cpp-python with CUDA tensor splitting.

    This is the primary backend. It uses GGUF quantized models and distributes
    weight tensors across multiple GPUs using the tensor_split parameter.

    How tensor splitting works at the CUDA level:
    1. Each weight tensor is assigned to a GPU based on cumulative split ratios
    2. During inference, cross-GPU data moves via CUDA peer-to-peer or host staging
    3. KV cache is also split proportionally across GPUs
    4. On PCIe 4.0 x16 (~32 GB/s), overhead is typically 5-15% for token generation
    """

    def __init__(self):
        self._model = None
        self._model_path: Path | None = None
        self._load_time: float = 0
        self._n_ctx: int = 0
        self._gpu_split: list[float] = []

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
            gpu_split: List of float ratios (e.g., [0.5, 0.5]).
            n_ctx: Context window size. Larger = more VRAM for KV cache.
            n_batch: Batch size for prompt processing.
            flash_attn: Use Flash Attention (recommended for Ada/Ampere+).
        """
        # Validate model file
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if model_path.suffix.lower() != ".gguf":
            raise ValueError(f"Expected .gguf file, got: {model_path.suffix}")

        # Unload existing model if any
        if self._model is not None:
            console.print("[dim]Unloading previous model...[/dim]")
            self.unload_model()

        # Import here to give a clear error if not installed
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python is not installed with CUDA support.\n"
                "Install it with:\n"
                "  pip install llama-cpp-python "
                "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124"
            )

        # Determine main_gpu (use GPU with most free VRAM for non-split tensors)
        main_gpu = 0
        if gpu_split:
            main_gpu = gpu_split.index(max(gpu_split))

        split_str = ", ".join(f"{r:.1%}" for r in gpu_split)
        console.print(f"\n[bold yellow]Loading model: {model_path.name}[/bold yellow]")
        console.print(f"[dim]  File size: {model_path.stat().st_size / (1024**3):.1f} GB[/dim]")
        console.print(f"[dim]  GPU split: [{split_str}] (main GPU: {main_gpu})[/dim]")
        console.print(f"[dim]  Context: {n_ctx} | Batch: {n_batch} | Flash Attn: {flash_attn}[/dim]")

        start = time.time()

        # Show progress spinner during load (can take 20-60 seconds)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Loading model into GPU VRAM...", total=None)

            try:
                self._model = Llama(
                    model_path=str(model_path),
                    n_gpu_layers=-1,  # Offload ALL layers to GPU
                    tensor_split=gpu_split,
                    main_gpu=main_gpu,
                    n_ctx=n_ctx,
                    n_batch=n_batch,
                    flash_attn=flash_attn,
                    verbose=False,  # Suppress llama.cpp internal logging
                )
            except Exception as e:
                progress.stop()
                error_msg = str(e).lower()

                if "cuda" in error_msg and ("out of memory" in error_msg or "alloc" in error_msg):
                    raise RuntimeError(
                        f"CUDA out of memory while loading model.\n\n"
                        f"Suggestions:\n"
                        f"  1. Reduce context length (current: {n_ctx}) with --ctx {n_ctx // 2}\n"
                        f"  2. Use a smaller quantization (Q4_K_M instead of Q5_K_M)\n"
                        f"  3. Close other GPU applications\n"
                        f"  4. Try partial CPU offload (not yet supported in this tool)\n\n"
                        f"Original error: {e}"
                    ) from e

                if "gguf" in error_msg or "invalid" in error_msg or "failed to load" in error_msg:
                    raise RuntimeError(
                        f"Failed to load GGUF model. The file may be corrupted or incompatible.\n"
                        f"  File: {model_path}\n"
                        f"  Error: {e}"
                    ) from e

                raise RuntimeError(f"Model loading failed: {e}") from e

            progress.update(task, description="[green]Model loaded!")

        self._load_time = time.time() - start
        self._model_path = model_path
        self._n_ctx = n_ctx
        self._gpu_split = gpu_split

        console.print(f"[bold green]Model ready in {self._load_time:.1f}s[/bold green]")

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
            temperature: Sampling temperature (0.0 = greedy, higher = more creative).
            top_p: Nucleus sampling threshold.
            repeat_penalty: Penalty for repeating tokens.
            stream: Whether to stream tokens.

        Yields:
            Token strings one at a time.
        """
        if self._model is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        # Clamp temperature to valid range
        temperature = max(0.0, min(2.0, temperature))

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
                yield (
                    "\n\n**[CUDA Out of Memory]** "
                    "The conversation context is too long for available VRAM. "
                    "Use `/clear` to reset the conversation, or `/stats` to check VRAM."
                )
            elif "context" in error_msg and ("full" in error_msg or "length" in error_msg):
                yield (
                    f"\n\n**[Context Full]** "
                    f"Maximum context length ({self._n_ctx} tokens) reached. "
                    f"Use `/clear` to reset."
                )
            else:
                raise

    def unload_model(self) -> None:
        """Unload model and free GPU memory."""
        if self._model is not None:
            del self._model
            self._model = None
            self._model_path = None
            self._n_ctx = 0
            self._gpu_split = []
            gc.collect()
            console.print("[yellow]Model unloaded, GPU memory freed.[/yellow]")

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

    @property
    def context_size(self) -> int:
        return self._n_ctx
