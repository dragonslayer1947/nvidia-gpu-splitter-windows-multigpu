"""GPU detection and VRAM querying via pynvml."""

from dataclasses import dataclass

import pynvml


@dataclass
class GPUInfo:
    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int
    used_vram_mb: int
    compute_capability: tuple[int, int]


def detect_gpus() -> list[GPUInfo]:
    """Detect all NVIDIA GPUs and return their info."""
    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            cc_major = pynvml.nvmlDeviceGetCudaComputeCapability(handle)

            gpus.append(GPUInfo(
                index=i,
                name=name,
                total_vram_mb=mem.total // (1024 * 1024),
                free_vram_mb=mem.free // (1024 * 1024),
                used_vram_mb=mem.used // (1024 * 1024),
                compute_capability=cc_major,
            ))
        return gpus
    finally:
        pynvml.nvmlShutdown()


def validate_multi_gpu(gpus: list[GPUInfo], min_gpus: int = 2) -> tuple[bool, str]:
    """Check if we have enough GPUs for splitting."""
    if len(gpus) < min_gpus:
        return False, f"Need at least {min_gpus} GPUs, found {len(gpus)}."

    # Warn about heterogeneous setups
    vram_sizes = {g.total_vram_mb for g in gpus}
    warning = ""
    if len(vram_sizes) > 1:
        warning = "GPUs have different VRAM sizes. Split ratios will be adjusted accordingly."

    return True, warning


def print_gpu_summary(gpus: list[GPUInfo]) -> None:
    """Print a formatted GPU summary."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="NVIDIA GPUs Detected")
    table.add_column("GPU", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Total VRAM", justify="right")
    table.add_column("Free VRAM", justify="right", style="yellow")
    table.add_column("Used VRAM", justify="right", style="red")
    table.add_column("Compute Cap.", justify="right")

    for gpu in gpus:
        table.add_row(
            str(gpu.index),
            gpu.name,
            f"{gpu.total_vram_mb} MB",
            f"{gpu.free_vram_mb} MB",
            f"{gpu.used_vram_mb} MB",
            f"{gpu.compute_capability[0]}.{gpu.compute_capability[1]}",
        )

    console.print(table)

    total_vram = sum(g.total_vram_mb for g in gpus)
    total_free = sum(g.free_vram_mb for g in gpus)
    console.print(f"\nTotal VRAM: {total_vram} MB | Total Free: {total_free} MB")
