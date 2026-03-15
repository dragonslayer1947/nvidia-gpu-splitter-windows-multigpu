"""Model downloading, discovery, and management."""

import os
from pathlib import Path

from rich.console import Console
from rich.table import Table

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
}


def discover_local_models(search_dir: Path) -> list[dict]:
    """Find all GGUF files in the given directory."""
    models = []
    if not search_dir.exists():
        return models

    for path in sorted(search_dir.rglob("*.gguf")):
        size_mb = path.stat().st_size // (1024 * 1024)
        models.append({
            "path": path,
            "filename": path.name,
            "size_mb": size_mb,
            "size_gb": round(size_mb / 1024, 1),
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
        # Find the first matching file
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


def print_recommended_models() -> None:
    """Display the curated list of recommended models."""
    table = Table(title="Recommended Models for Multi-GPU")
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
        table = Table()
        table.add_column("#", style="cyan", width=3)
        table.add_column("Filename", style="green")
        table.add_column("Size", justify="right", style="yellow")

        for i, m in enumerate(local_models, 1):
            table.add_row(str(i), m["filename"], f"{m['size_gb']} GB")

        console.print(table)

    console.print("\n[bold]Available for Download:[/bold]")
    print_recommended_models()

    console.print()
    if local_models:
        console.print("[dim]Enter a number to select a local model, or 'd<number>' to download (e.g., d1).[/dim]")
    else:
        console.print("[dim]Enter a number to download a model.[/dim]")

    while True:
        try:
            choice = input("\nSelect model: ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if not choice:
            continue

        # Download choice
        if choice.lower().startswith("d"):
            try:
                idx = int(choice[1:]) - 1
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
                else:
                    console.print("[red]Invalid download number.[/red]")
            except ValueError:
                console.print("[red]Invalid input. Use d1, d2, etc.[/red]")
            continue

        # Local model choice
        try:
            idx = int(choice) - 1
            if local_models and 0 <= idx < len(local_models):
                return local_models[idx]["path"]
            # If no local models, treat as download index
            elif not local_models:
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
            if p.exists() and p.suffix == ".gguf":
                return p
            console.print("[red]Invalid input. Enter a number or a path to a .gguf file.[/red]")
