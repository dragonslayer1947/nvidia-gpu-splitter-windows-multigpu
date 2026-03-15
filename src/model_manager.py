"""Model downloading, discovery, validation, and management."""

import os
import shutil
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

# Curated models that work well on 2x 20GB GPUs
RECOMMENDED_MODELS = {
    "qwen25-32b-q5": {
        "repo_id": "Qwen/Qwen2.5-32B-Instruct-GGUF",
        "filename": "qwen2.5-32b-instruct-q5_k_m*.gguf",
        "display_name": "Qwen 2.5 32B Instruct (Q5_K_M)",
        "estimated_size_gb": 23,
        "description": "Best quality for 2x20GB. Recommended.",
    },
    "qwen25-32b-q4": {
        "repo_id": "Qwen/Qwen2.5-32B-Instruct-GGUF",
        "filename": "qwen2.5-32b-instruct-q4_k_m*.gguf",
        "display_name": "Qwen 2.5 32B Instruct (Q4_K_M)",
        "estimated_size_gb": 19,
        "description": "Good quality, more headroom for context.",
    },
    "qwen25-14b-q8": {
        "repo_id": "Qwen/Qwen2.5-14B-Instruct-GGUF",
        "filename": "qwen2.5-14b-instruct-q8_0.gguf",
        "display_name": "Qwen 2.5 14B Instruct (Q8_0)",
        "estimated_size_gb": 15,
        "description": "Highest quality 14B. Fits on single GPU.",
    },
    "deepseek-r1-32b-q5": {
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M.gguf",
        "display_name": "DeepSeek R1 Distill 32B (Q5_K_M)",
        "estimated_size_gb": 23,
        "description": "Strong reasoning model. Needs 2 GPUs.",
    },
    "deepseek-r1-32b-q4": {
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        "filename": "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf",
        "display_name": "DeepSeek R1 Distill 32B (Q4_K_M)",
        "estimated_size_gb": 19,
        "description": "Reasoning model, lighter quantization.",
    },
    "llama3-8b-q8": {
        "repo_id": "QuantFactory/Meta-Llama-3.1-8B-Instruct-GGUF",
        "filename": "Meta-Llama-3.1-8B-Instruct.Q8_0.gguf",
        "display_name": "Llama 3.1 8B Instruct (Q8_0)",
        "estimated_size_gb": 8,
        "description": "Fast, fits single GPU. Good for testing.",
    },
}

# GGUF magic number for validation
GGUF_MAGIC = b"GGUF"


def validate_gguf(filepath: Path) -> tuple[bool, str]:
    """Validate that a file is a valid GGUF file by checking the magic number."""
    if not filepath.exists():
        return False, f"File not found: {filepath}"

    if filepath.stat().st_size < 8:
        return False, f"File too small to be a GGUF model: {filepath.stat().st_size} bytes"

    try:
        with open(filepath, "rb") as f:
            magic = f.read(4)
        if magic != GGUF_MAGIC:
            return False, f"Not a valid GGUF file (magic: {magic!r}, expected: {GGUF_MAGIC!r})"
    except PermissionError:
        return False, f"Permission denied reading: {filepath}"
    except OSError as e:
        return False, f"Error reading file: {e}"

    return True, "Valid GGUF file"


def check_disk_space(dest_dir: Path, required_gb: float) -> tuple[bool, float]:
    """Check if there's enough disk space for a download.

    Returns (has_space, available_gb).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(str(dest_dir))
    available_gb = usage.free / (1024 ** 3)
    return available_gb >= required_gb, available_gb


def discover_local_models(search_dir: Path) -> list[dict]:
    """Find all GGUF files in the given directory."""
    models = []
    if not search_dir.exists():
        return models

    for path in sorted(search_dir.rglob("*.gguf")):
        # Skip split parts (only count the first part)
        stem = path.stem
        if "-000" in stem and "-00001-of-" not in stem:
            continue

        size_mb = path.stat().st_size // (1024 * 1024)
        valid, msg = validate_gguf(path)

        models.append({
            "path": path,
            "filename": path.name,
            "size_mb": size_mb,
            "size_gb": round(size_mb / 1024, 1),
            "valid": valid,
            "validation_msg": msg,
        })

    return models


def download_model(
    repo_id: str,
    filename: str,
    dest_dir: Path,
) -> Path:
    """Download a GGUF model from HuggingFace Hub.

    Supports single files and glob patterns for split GGUF files.
    Returns the path to the downloaded file (or first file for splits).
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)

    # Check if it's a glob pattern (split files)
    if "*" in filename:
        console.print(f"[yellow]Downloading split model files matching: {filename}[/yellow]")
        local_dir = snapshot_download(
            repo_id=repo_id,
            allow_patterns=[filename],
            local_dir=str(dest_dir / repo_id.split("/")[-1]),
        )
        local_path = Path(local_dir)
        gguf_files = sorted(local_path.rglob("*.gguf"))
        if not gguf_files:
            raise FileNotFoundError(f"No GGUF files found after download in {local_path}")
        return gguf_files[0]
    else:
        console.print(f"[yellow]Downloading: {repo_id}/{filename}[/yellow]")
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dest_dir),
        )
        return Path(local_path)


def download_from_hf(
    repo_id: str,
    filename: str | None,
    dest_dir: Path,
) -> Path:
    """Download any GGUF model from a HuggingFace repo.

    If filename is not specified, lists available GGUF files in the repo
    and lets the user pick one.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    dest_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        # List available GGUF files in the repo
        console.print(f"[dim]Scanning {repo_id} for GGUF files...[/dim]")
        try:
            files = api.list_repo_files(repo_id)
        except Exception as e:
            raise ValueError(f"Could not access repo '{repo_id}': {e}")

        gguf_files = [f for f in files if f.endswith(".gguf")]
        if not gguf_files:
            raise ValueError(f"No GGUF files found in repo: {repo_id}")

        # Show available files
        console.print(f"\n[bold]GGUF files in {repo_id}:[/bold]")
        for i, f in enumerate(gguf_files, 1):
            console.print(f"  {i}. {f}")

        while True:
            try:
                choice = input(f"\nSelect file (1-{len(gguf_files)}): ").strip()
                idx = int(choice) - 1
                if 0 <= idx < len(gguf_files):
                    filename = gguf_files[idx]
                    break
                console.print("[red]Invalid number.[/red]")
            except (ValueError, EOFError, KeyboardInterrupt):
                return None

    console.print(f"[yellow]Downloading: {repo_id}/{filename}[/yellow]")
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest_dir),
    )
    return Path(local_path)


def print_recommended_models() -> None:
    """Display the curated list of recommended models."""
    table = Table(title="Recommended Models for Multi-GPU", border_style="cyan")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Key", style="green")
    table.add_column("Model", style="white")
    table.add_column("Size", justify="right", style="yellow")
    table.add_column("Description")

    for i, (key, info) in enumerate(RECOMMENDED_MODELS.items(), 1):
        table.add_row(
            str(i),
            key,
            info["display_name"],
            f"~{info['estimated_size_gb']} GB",
            info["description"],
        )

    console.print(table)


def interactive_model_select(model_dir: Path) -> Path | None:
    """Interactive model selection: pick local model or download one."""
    local_models = discover_local_models(model_dir)

    if local_models:
        console.print("\n[bold]Local Models:[/bold]")
        table = Table(border_style="green")
        table.add_column("#", style="cyan", width=3)
        table.add_column("Filename", style="green")
        table.add_column("Size", justify="right", style="yellow")
        table.add_column("Status", style="dim")

        for i, m in enumerate(local_models, 1):
            status = "[green]valid[/green]" if m["valid"] else f"[red]{m['validation_msg']}[/red]"
            table.add_row(str(i), m["filename"], f"{m['size_gb']} GB", status)

        console.print(table)

    console.print("\n[bold]Available for Download:[/bold]")
    print_recommended_models()

    console.print()
    console.print(Panel(
        "[dim]Enter a number for a local model\n"
        "Enter 'd<number>' to download a recommended model (e.g., d1)\n"
        "Enter 'hf <repo_id>' to download from any HuggingFace repo\n"
        "Enter a file path to load a specific .gguf file[/dim]",
        title="Selection",
        border_style="dim",
    ))

    while True:
        try:
            choice = input("\nSelect model: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if not choice:
            continue

        # HuggingFace repo download
        if choice.lower().startswith("hf "):
            repo_id = choice[3:].strip()
            try:
                path = download_from_hf(repo_id, None, model_dir)
                if path:
                    console.print(f"[green]Downloaded to: {path}[/green]")
                    return path
            except Exception as e:
                console.print(f"[red]Download failed: {e}[/red]")
            continue

        # Download from recommended list
        if choice.lower().startswith("d"):
            try:
                idx = int(choice[1:]) - 1
                keys = list(RECOMMENDED_MODELS.keys())
                if 0 <= idx < len(keys):
                    model_info = RECOMMENDED_MODELS[keys[idx]]

                    # Check disk space
                    has_space, available = check_disk_space(
                        model_dir, model_info["estimated_size_gb"] * 1.1
                    )
                    if not has_space:
                        console.print(
                            f"[red]Insufficient disk space! "
                            f"Need ~{model_info['estimated_size_gb']} GB, "
                            f"available: {available:.1f} GB[/red]"
                        )
                        continue

                    path = download_model(
                        model_info["repo_id"],
                        model_info["filename"],
                        model_dir,
                    )
                    console.print(f"[green]Downloaded to: {path}[/green]")
                    return path
                else:
                    console.print("[red]Invalid download number.[/red]")
            except ValueError:
                console.print("[red]Invalid input. Use d1, d2, etc.[/red]")
            continue

        # Local model selection by number
        try:
            idx = int(choice) - 1
            if local_models and 0 <= idx < len(local_models):
                selected = local_models[idx]
                if not selected["valid"]:
                    console.print(f"[yellow]Warning: {selected['validation_msg']}[/yellow]")
                    confirm = input("Load anyway? (y/n): ").strip().lower()
                    if confirm != "y":
                        continue
                return selected["path"]
            elif not local_models:
                # If no local models, treat number as download index
                keys = list(RECOMMENDED_MODELS.keys())
                if 0 <= idx < len(keys):
                    model_info = RECOMMENDED_MODELS[keys[idx]]
                    path = download_model(
                        model_info["repo_id"],
                        model_info["filename"],
                        model_dir,
                    )
                    console.print(f"[green]Downloaded to: {path}[/green]")
                    return path
            console.print("[red]Invalid number.[/red]")
        except ValueError:
            # Maybe it's a direct path
            p = Path(choice)
            if p.exists() and p.suffix.lower() == ".gguf":
                return p
            console.print("[red]Invalid input. Enter a number or a path to a .gguf file.[/red]")
