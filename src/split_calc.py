"""Tensor split ratio calculation for multi-GPU inference."""

import os
from pathlib import Path

from src.gpu_detect import GPUInfo

# Reserved VRAM per GPU (MB) for KV cache, CUDA overhead, and OS/display.
# Breakdown: ~500MB CUDA context + ~500-800MB KV cache (4K ctx) + ~200MB OS
DEFAULT_VRAM_RESERVE_MB = 1500


def calculate_split_ratios(
    gpus: list[GPUInfo],
    model_size_mb: int | None = None,
    vram_reserve_mb: int = DEFAULT_VRAM_RESERVE_MB,
    gpu_indices: list[int] | None = None,
) -> list[float]:
    """Calculate optimal tensor split ratios based on available VRAM.

    Returns a list of floats that sum to 1.0, one per GPU, representing
    what proportion of the model each GPU should hold.

    The ratios are proportional to each GPU's usable free VRAM (free minus reserve).
    GPU 0 on Windows typically has less free VRAM due to display driver overhead.
    """
    if gpu_indices is not None:
        gpus = [g for g in gpus if g.index in gpu_indices]

    if not gpus:
        raise ValueError("No GPUs available for splitting.")

    # Calculate usable VRAM per GPU
    usable = []
    for gpu in gpus:
        free = gpu.free_vram_mb - vram_reserve_mb
        if free <= 0:
            raise ValueError(
                f"GPU {gpu.index} ({gpu.name}) has only {gpu.free_vram_mb} MB free. "
                f"Need at least {vram_reserve_mb} MB reserve. "
                f"Close other applications using this GPU."
            )
        usable.append(free)

    total_usable = sum(usable)

    # Check if model fits
    if model_size_mb is not None and model_size_mb > total_usable:
        deficit_mb = model_size_mb - total_usable
        raise ValueError(
            f"Model ({model_size_mb} MB / {model_size_mb / 1024:.1f} GB) is too large "
            f"for available VRAM ({total_usable} MB usable across {len(gpus)} GPUs). "
            f"Short by {deficit_mb} MB.\n"
            f"Suggestions:\n"
            f"  - Use a lower quantization (Q4_K_M instead of Q5_K_M saves ~20%)\n"
            f"  - Close other GPU applications to free VRAM\n"
            f"  - Reduce context length to lower VRAM reserve needs"
        )

    # Calculate proportional ratios
    ratios = [u / total_usable for u in usable]
    return ratios


def validate_manual_split(split_str: str, num_gpus: int) -> list[float]:
    """Validate and parse a manual split ratio string like '0.5,0.5'.

    Raises ValueError with descriptive message on invalid input.
    """
    try:
        ratios = [float(x.strip()) for x in split_str.split(",")]
    except ValueError:
        raise ValueError(
            f"Invalid split format: '{split_str}'. "
            f"Expected comma-separated numbers like '0.5,0.5'."
        )

    if len(ratios) != num_gpus:
        raise ValueError(
            f"Split has {len(ratios)} values but {num_gpus} GPUs detected. "
            f"Provide exactly {num_gpus} values (e.g., "
            f"{','.join(['0.' + str(10 // num_gpus)] * num_gpus)})"
        )

    for i, r in enumerate(ratios):
        if r < 0:
            raise ValueError(f"Split ratio {i} is negative ({r}). All values must be >= 0.")

    total = sum(ratios)
    if total <= 0:
        raise ValueError("Split ratios sum to 0. At least one must be positive.")

    # Normalize to sum to 1.0 (user doesn't need to provide exact ratios)
    ratios = [r / total for r in ratios]
    return ratios


def estimate_model_size_from_gguf(filepath: str) -> int:
    """Estimate model size in MB by reading GGUF file size.

    Also handles split GGUF files (e.g., model-00001-of-00003.gguf) by
    summing all parts.
    """
    path = Path(filepath)

    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")

    # Check for split files
    name = path.stem
    if "-00001-of-" in name:
        # This is part 1 of a split model. Find all parts.
        pattern = name.split("-00001-of-")[0] + "-*-of-*.gguf"
        parts = sorted(path.parent.glob(pattern))
        if parts:
            total_bytes = sum(p.stat().st_size for p in parts)
            return total_bytes // (1024 * 1024)

    size_bytes = path.stat().st_size
    return size_bytes // (1024 * 1024)


def estimate_model_size_from_name(filename: str) -> int | None:
    """Heuristic: estimate model size from filename patterns.

    Examples:
        qwen2.5-32b-instruct-q4_k_m.gguf -> ~19000 MB
        qwen2.5-32b-instruct-q5_k_m.gguf -> ~23000 MB
        qwen2.5-32b-instruct-q8_0.gguf   -> ~34000 MB
    """
    filename_lower = filename.lower()

    # Extract parameter count
    param_count = None
    for marker in ["72b", "70b", "34b", "32b", "14b", "13b", "8b", "7b", "3b", "1b"]:
        if marker in filename_lower:
            param_count = float(marker.rstrip("b"))
            break

    if param_count is None:
        return None

    # Estimate bytes per parameter based on quantization
    quant_bpp = {
        "q2_k": 2.5, "q3_k_s": 3.0, "q3_k_m": 3.5, "q3_k_l": 3.75,
        "q4_0": 4.0, "q4_1": 4.5, "q4_k_s": 4.25, "q4_k_m": 4.5,
        "q5_0": 5.0, "q5_1": 5.5, "q5_k_s": 5.25, "q5_k_m": 5.5,
        "q6_k": 6.5, "q8_0": 8.0,
        "f16": 16.0, "f32": 32.0,
    }

    bpp = None
    for quant, bits in quant_bpp.items():
        if quant in filename_lower:
            bpp = bits
            break

    if bpp is None:
        bpp = 4.5  # Default assumption: Q4_K_M

    size_mb = int(param_count * bpp * 1e9 / 8 / (1024 * 1024))
    return max(size_mb, 1)  # Ensure non-zero


def check_model_fit(
    gpus: list[GPUInfo],
    model_size_mb: int,
    n_ctx: int = 4096,
    vram_reserve_mb: int = DEFAULT_VRAM_RESERVE_MB,
) -> dict:
    """Check if a model fits across the GPUs and provide recommendations."""
    total_free = sum(g.free_vram_mb for g in gpus)
    total_usable = sum(max(0, g.free_vram_mb - vram_reserve_mb) for g in gpus)

    fits = model_size_mb <= total_usable

    result = {
        "fits": fits,
        "model_size_mb": model_size_mb,
        "total_free_mb": total_free,
        "total_usable_mb": total_usable,
        "headroom_mb": total_usable - model_size_mb,
    }

    if not fits:
        suggestions = []
        if n_ctx > 2048:
            suggestions.append(
                f"Reduce context length from {n_ctx} to {n_ctx // 2} "
                f"(saves ~{(n_ctx - n_ctx // 2) * 0.2:.0f} MB KV cache)"
            )
        suggestions.append("Use a lower quantization (Q4_K_M saves ~20% vs Q5_K_M)")
        suggestions.append("Close other GPU applications to free VRAM")
        result["suggestions"] = suggestions

    return result
