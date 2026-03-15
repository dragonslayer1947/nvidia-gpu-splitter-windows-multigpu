"""VRAM monitoring and OOM prediction utilities."""

import pynvml


def get_vram_usage() -> dict[int, dict]:
    """Query current VRAM usage for all GPUs.

    Returns dict keyed by GPU index:
        {0: {"total_mb": 20475, "used_mb": 15000, "free_mb": 5475}, ...}
    """
    pynvml.nvmlInit()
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
        pynvml.nvmlShutdown()


def format_vram_status(usage: dict[int, dict]) -> str:
    """Format VRAM usage into a compact status string."""
    parts = []
    for idx in sorted(usage.keys()):
        info = usage[idx]
        used_gb = info["used_mb"] / 1024
        total_gb = info["total_mb"] / 1024
        pct = info["used_mb"] / info["total_mb"] * 100
        parts.append(f"GPU {idx}: {used_gb:.1f}/{total_gb:.1f} GB ({pct:.0f}%)")
    return " | ".join(parts)


def check_vram_warning(usage: dict[int, dict], threshold_mb: int = 500) -> str | None:
    """Return a warning string if any GPU is running low on free VRAM."""
    warnings = []
    for idx in sorted(usage.keys()):
        if usage[idx]["free_mb"] < threshold_mb:
            warnings.append(
                f"GPU {idx} has only {usage[idx]['free_mb']} MB free! "
                f"Consider using /clear to reset context."
            )
    return "\n".join(warnings) if warnings else None
