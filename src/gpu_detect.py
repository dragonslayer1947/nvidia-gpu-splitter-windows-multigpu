"""GPU detection and VRAM querying via pynvml."""

from dataclasses import dataclass


@dataclass
class GPUInfo:
    index: int
    name: str
    total_vram_mb: int
    free_vram_mb: int
    used_vram_mb: int
    compute_capability: tuple[int, int]

    @property
    def total_vram_gb(self) -> float:
        return round(self.total_vram_mb / 1024, 1)

    @property
    def free_vram_gb(self) -> float:
        return round(self.free_vram_mb / 1024, 1)

    @property
    def usage_pct(self) -> float:
        if self.total_vram_mb == 0:
            return 0.0
        return self.used_vram_mb / self.total_vram_mb * 100


def detect_gpus() -> list[GPUInfo]:
    """Detect all NVIDIA GPUs and return their info.

    Raises:
        RuntimeError: If NVIDIA drivers are not installed or pynvml fails.
    """
    try:
        import pynvml
    except ImportError:
        raise RuntimeError(
            "pynvml is not installed. Install it with: pip install pynvml"
        )

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as e:
        raise RuntimeError(
            f"Failed to initialize NVIDIA Management Library.\n"
            f"Make sure NVIDIA drivers are installed and up to date.\n"
            f"Error: {e}"
        ) from e

    try:
        count = pynvml.nvmlDeviceGetCount()
        if count == 0:
            raise RuntimeError("No NVIDIA GPUs detected. Check your hardware and drivers.")

        gpus = []
        for i in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)

            try:
                cc = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            except Exception:
                cc = (0, 0)

            gpus.append(GPUInfo(
                index=i,
                name=name,
                total_vram_mb=mem.total // (1024 * 1024),
                free_vram_mb=mem.free // (1024 * 1024),
                used_vram_mb=mem.used // (1024 * 1024),
                compute_capability=cc,
            ))
        return gpus
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def validate_multi_gpu(gpus: list[GPUInfo], min_gpus: int = 2) -> tuple[bool, str]:
    """Check if we have enough GPUs for splitting."""
    if len(gpus) < min_gpus:
        return False, f"Need at least {min_gpus} GPUs, found {len(gpus)}."

    # Warn about heterogeneous setups
    vram_sizes = {g.total_vram_mb for g in gpus}
    warning = ""
    if len(vram_sizes) > 1:
        warning = (
            "GPUs have different VRAM sizes. "
            "Split ratios will be adjusted proportionally."
        )

    return True, warning


def print_gpu_summary(gpus: list[GPUInfo]) -> None:
    """Print a formatted GPU summary with visual VRAM bars."""
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="NVIDIA GPUs Detected", border_style="cyan")
    table.add_column("GPU", style="cyan")
    table.add_column("Name", style="green")
    table.add_column("Total VRAM", justify="right")
    table.add_column("Free VRAM", justify="right", style="yellow")
    table.add_column("Used VRAM", justify="right", style="red")
    table.add_column("Usage", justify="left")
    table.add_column("CC", justify="right")

    for gpu in gpus:
        # Visual bar
        bar_len = 15
        pct = gpu.usage_pct
        filled = int(pct / 100 * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        color = "green" if pct < 50 else ("yellow" if pct < 80 else "red")

        table.add_row(
            str(gpu.index),
            gpu.name,
            f"{gpu.total_vram_gb} GB",
            f"{gpu.free_vram_gb} GB",
            f"{gpu.used_vram_mb} MB",
            f"[{color}]{bar} {pct:.0f}%[/{color}]",
            f"{gpu.compute_capability[0]}.{gpu.compute_capability[1]}",
        )

    console.print(table)

    total_vram = sum(g.total_vram_mb for g in gpus)
    total_free = sum(g.free_vram_mb for g in gpus)
    console.print(
        f"\n[bold]Total:[/bold] {total_vram / 1024:.1f} GB VRAM | "
        f"{total_free / 1024:.1f} GB Free | "
        f"{len(gpus)} GPU(s)"
    )
