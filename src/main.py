"""GPU Splitter - Run LLMs across multiple NVIDIA GPUs on Windows.

CLI entry point for detecting GPUs, downloading models, and running
interactive chat with models split across multiple GPUs.
"""

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config_manager import load_config
from src.gpu_detect import detect_gpus, print_gpu_summary, validate_multi_gpu
from src.model_manager import (
    discover_local_models,
    download_model,
    interactive_model_select,
    print_recommended_models,
    RECOMMENDED_MODELS,
)
from src.split_calc import (
    calculate_split_ratios,
    check_model_fit,
    estimate_model_size_from_gguf,
    estimate_model_size_from_name,
)

console = Console()


@click.group()
def cli():
    """GPU Splitter - Run LLMs across multiple NVIDIA GPUs."""
    pass


@cli.command()
def info():
    """Show GPU information and system status."""
    console.print(Panel("[bold]GPU Splitter - System Info[/bold]", style="cyan"))

    try:
        gpus = detect_gpus()
    except Exception as e:
        console.print(f"[red]Failed to detect GPUs: {e}[/red]")
        console.print("[dim]Make sure NVIDIA drivers are installed.[/dim]")
        return

    print_gpu_summary(gpus)

    valid, msg = validate_multi_gpu(gpus)
    if valid:
        console.print(f"\n[green]Multi-GPU ready! ({len(gpus)} GPUs detected)[/green]")
        if msg:
            console.print(f"[yellow]{msg}[/yellow]")

        # Show auto-calculated split
        try:
            ratios = calculate_split_ratios(gpus)
            ratio_str = ", ".join(f"GPU {g.index}: {r:.1%}" for g, r in zip(gpus, ratios))
            console.print(f"[dim]Auto split ratios: {ratio_str}[/dim]")
        except Exception as e:
            console.print(f"[yellow]Could not calculate split: {e}[/yellow]")
    else:
        console.print(f"\n[red]{msg}[/red]")

    # Show local models
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]
    local_models = discover_local_models(model_dir)
    if local_models:
        console.print(f"\n[bold]Local models ({model_dir}):[/bold]")
        for m in local_models:
            console.print(f"  {m['filename']} ({m['size_gb']} GB)")


@cli.command(name="list")
def list_models():
    """List local and recommended models."""
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    local_models = discover_local_models(model_dir)
    if local_models:
        console.print("[bold]Local Models:[/bold]")
        for i, m in enumerate(local_models, 1):
            console.print(f"  {i}. {m['filename']} ({m['size_gb']} GB)")
        console.print()

    console.print("[bold]Recommended Models for Download:[/bold]")
    print_recommended_models()


@cli.command()
@click.argument("model_key", required=False)
def download(model_key: str | None):
    """Download a model from HuggingFace Hub.

    MODEL_KEY is one of the recommended model keys (run 'list' to see them).
    If not provided, shows an interactive picker.
    """
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    if model_key:
        if model_key not in RECOMMENDED_MODELS:
            console.print(f"[red]Unknown model key: {model_key}[/red]")
            console.print(f"[dim]Available: {', '.join(RECOMMENDED_MODELS.keys())}[/dim]")
            return
        info = RECOMMENDED_MODELS[model_key]
        try:
            path = download_model(info["repo_id"], info["filename"], model_dir)
            console.print(f"[green]Downloaded to: {path}[/green]")
        except Exception as e:
            console.print(f"[red]Download failed: {e}[/red]")
    else:
        interactive_model_select(model_dir)


@cli.command()
@click.option("--model", "-m", type=click.Path(exists=False), default=None,
              help="Path to a .gguf model file.")
@click.option("--ctx", "-c", type=int, default=None,
              help="Context window size (default: from config).")
@click.option("--split", "-s", type=str, default=None,
              help="Manual tensor split ratios, e.g., '0.5,0.5'.")
@click.option("--temp", "-t", type=float, default=None,
              help="Temperature for generation.")
@click.option("--no-flash", is_flag=True, default=False,
              help="Disable Flash Attention.")
def run(model, ctx, split, temp, no_flash):
    """Load a model across GPUs and start an interactive chat."""
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    console.print(Panel("[bold]GPU Splitter[/bold]\nMulti-GPU LLM Inference", style="cyan"))

    # 1. Detect GPUs
    try:
        gpus = detect_gpus()
    except Exception as e:
        console.print(f"[red]GPU detection failed: {e}[/red]")
        return

    print_gpu_summary(gpus)

    valid, msg = validate_multi_gpu(gpus, min_gpus=1)
    if not valid:
        console.print(f"[red]{msg}[/red]")
        return
    if msg:
        console.print(f"[yellow]{msg}[/yellow]")

    # 2. Select model
    model_path = None
    if model:
        model_path = Path(model)
        if not model_path.exists():
            console.print(f"[red]Model file not found: {model}[/red]")
            return
    else:
        console.print()
        model_path = interactive_model_select(model_dir)
        if model_path is None:
            console.print("[yellow]No model selected. Exiting.[/yellow]")
            return

    # 3. Calculate split ratios
    model_size_mb = estimate_model_size_from_gguf(str(model_path))
    console.print(f"\n[dim]Model size: {model_size_mb / 1024:.1f} GB[/dim]")

    vram_reserve = config["gpu"]["vram_reserve_mb"]

    if split:
        gpu_split = [float(x) for x in split.split(",")]
        console.print(f"[dim]Using manual split: {gpu_split}[/dim]")
    else:
        try:
            gpu_split = calculate_split_ratios(gpus, model_size_mb, vram_reserve)
            ratio_str = ", ".join(f"GPU {g.index}: {r:.1%}" for g, r in zip(gpus, gpu_split))
            console.print(f"[dim]Auto split: {ratio_str}[/dim]")
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return

    # 4. Check fit
    n_ctx = ctx or config["inference"]["n_ctx"]
    fit_result = check_model_fit(gpus, model_size_mb, n_ctx, vram_reserve)
    if not fit_result["fits"]:
        console.print(f"\n[red]Model may not fit! Headroom: {fit_result['headroom_mb']} MB[/red]")
        for suggestion in fit_result.get("suggestions", []):
            console.print(f"  [yellow]- {suggestion}[/yellow]")
        console.print("[dim]Attempting to load anyway...[/dim]")

    # 5. Load model
    from src.backends.llamacpp_backend import LlamaCppBackend

    backend = LlamaCppBackend()
    try:
        backend.load_model(
            model_path=model_path,
            gpu_split=gpu_split,
            n_ctx=n_ctx,
            n_batch=config["inference"]["n_batch"],
            flash_attn=not no_flash and config["inference"]["flash_attn"],
        )
    except RuntimeError as e:
        console.print(f"\n[red]Failed to load model:[/red]\n{e}")
        return
    except Exception as e:
        console.print(f"\n[red]Unexpected error loading model: {e}[/red]")
        return

    # 6. Start chat
    from src.chat.interface import ChatInterface

    temperature = temp or config["generation"]["temperature"]

    chat = ChatInterface(
        backend=backend,
        system_prompt=config["chat"]["system_prompt"],
        max_tokens=config["generation"]["max_tokens"],
        temperature=temperature,
        top_p=config["generation"]["top_p"],
        repeat_penalty=config["generation"]["repeat_penalty"],
    )

    try:
        chat.run()
    finally:
        backend.unload_model()


if __name__ == "__main__":
    cli()
