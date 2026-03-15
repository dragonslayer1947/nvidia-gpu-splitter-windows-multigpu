"""VRAM monitoring and OOM prediction utilities."""


def get_vram_usage() -> dict[int, dict]:
    """Query current VRAM usage for all GPUs.

    Returns dict keyed by GPU index:
        {0: {"total_mb": 20475, "used_mb": 15000, "free_mb": 5475}, ...}

    Raises RuntimeError if pynvml fails.
    """
    try:
        import pynvml
    except ImportError:
        raise RuntimeError("pynvml is not installed.")

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as e:
        raise RuntimeError(f"NVIDIA driver error: {e}") from e

    try:
        count = pynvml.nvmlDeviceGetCount()
        usage = {}
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            usage[i] = {
                "total_mb": mem.total // (1024 * 1024),
                "used_mb": mem.used // (1024 * 1024),
                "free_mb": mem.free // (1024 * 1024),
            }
        return usage
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def format_vram_status(usage: dict[int, dict]) -> str:
    """Format VRAM usage into a compact status string."""
    parts = []
    for idx in sorted(usage.keys()):
        info = usage[idx]
        used_gb = info["used_mb"] / 1024
        total_gb = info["total_mb"] / 1024
        pct = info["used_mb"] / info["total_mb"] * 100 if info["total_mb"] > 0 else 0
        parts.append(f"GPU {idx}: {used_gb:.1f}/{total_gb:.1f} GB ({pct:.0f}%)")
    return " | ".join(parts)


def check_vram_warning(usage: dict[int, dict], threshold_mb: int = 500) -> str | None:
    """Return a warning string if any GPU is running low on free VRAM."""
    warnings = []
    for idx in sorted(usage.keys()):
        free = usage[idx]["free_mb"]
        if free < threshold_mb:
            warnings.append(
                f"GPU {idx} critically low: only {free} MB free! "
                f"Use /clear to reset context."
            )
    return "\n".join(warnings) if warnings else None
