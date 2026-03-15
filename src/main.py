"""GPU Splitter - Run LLMs across multiple NVIDIA GPUs on Windows.

CLI entry point for detecting GPUs, downloading models, running
interactive chat, benchmarking, and serving an OpenAI-compatible API.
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
    download_from_hf,
    interactive_model_select,
    print_recommended_models,
    RECOMMENDED_MODELS,
)
from src.split_calc import (
    calculate_split_ratios,
    check_model_fit,
    estimate_model_size_from_gguf,
    validate_manual_split,
)

console = Console()


# ─── Shared helpers ──────────────────────────────────────────────────────────

def _detect_and_show_gpus() -> list | None:
    """Detect GPUs and print summary. Returns GPU list or None on failure."""
    try:
        gpus = detect_gpus()
    except Exception as e:
        console.print(f"[red]GPU detection failed: {e}[/red]")
        return None
    print_gpu_summary(gpus)
    return gpus


def _resolve_model(model_path: str | None, model_dir: Path) -> Path | None:
    """Resolve model from CLI arg or interactive selection."""
    if model_path:
        path = Path(model_path)
        if not path.exists():
            console.print(f"[red]Model file not found: {model_path}[/red]")
            return None
        return path

    console.print()
    return interactive_model_select(model_dir)


def _load_backend(model_path, gpus, config, ctx_override, split_override, no_flash):
    """Load model into backend. Returns (backend, gpu_split) or (None, None) on failure."""
    from src.backends.llamacpp_backend import LlamaCppBackend

    # Calculate model size
    try:
        model_size_mb = estimate_model_size_from_gguf(str(model_path))
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        return None, None

    console.print(f"\n[dim]Model size: {model_size_mb / 1024:.1f} GB[/dim]")

    vram_reserve = config["gpu"]["vram_reserve_mb"]
    n_ctx = ctx_override or config["inference"]["n_ctx"]

    # Calculate or validate split ratios
    if split_override:
        try:
            gpu_split = validate_manual_split(split_override, len(gpus))
            ratio_str = ", ".join(f"GPU {g.index}: {r:.1%}" for g, r in zip(gpus, gpu_split))
            console.print(f"[dim]Manual split: {ratio_str}[/dim]")
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return None, None
    else:
        try:
            gpu_split = calculate_split_ratios(gpus, model_size_mb, vram_reserve)
            ratio_str = ", ".join(f"GPU {g.index}: {r:.1%}" for g, r in zip(gpus, gpu_split))
            console.print(f"[dim]Auto split: {ratio_str}[/dim]")
        except ValueError as e:
            console.print(f"[red]{e}[/red]")
            return None, None

    # Check fit and warn if tight
    fit_result = check_model_fit(gpus, model_size_mb, n_ctx, vram_reserve)
    if not fit_result["fits"]:
        console.print(f"\n[bold red]Warning: Model may not fit![/bold red]")
        console.print(f"[red]  Headroom: {fit_result['headroom_mb']} MB (negative = overcommit)[/red]")
        for s in fit_result.get("suggestions", []):
            console.print(f"  [yellow]- {s}[/yellow]")
        console.print("[dim]Attempting to load anyway...[/dim]")
    elif fit_result["headroom_mb"] < 2000:
        console.print(f"[yellow]  Tight fit: only {fit_result['headroom_mb']} MB headroom[/yellow]")

    # Load model
    backend = LlamaCppBackend()
    try:
        backend.load_model(
            model_path=model_path,
            gpu_split=gpu_split,
            n_ctx=n_ctx,
            n_batch=config["inference"]["n_batch"],
            flash_attn=not no_flash and config["inference"]["flash_attn"],
        )
    except (RuntimeError, ImportError, FileNotFoundError) as e:
        console.print(f"\n[bold red]Failed to load model:[/bold red]\n{e}")
        return None, None
    except Exception as e:
        console.print(f"\n[red]Unexpected error: {type(e).__name__}: {e}[/red]")
        return None, None

    return backend, gpu_split


# ─── CLI ─────────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """GPU Splitter - Run LLMs across multiple NVIDIA GPUs."""
    pass


@cli.command()
def info():
    """Show GPU information and system status."""
    console.print(Panel("[bold]GPU Splitter - System Info[/bold]", style="cyan"))

    gpus = _detect_and_show_gpus()
    if not gpus:
        return

    valid, msg = validate_multi_gpu(gpus)
    if valid:
        console.print(f"\n[green]Multi-GPU ready! ({len(gpus)} GPUs detected)[/green]")
        if msg:
            console.print(f"[yellow]{msg}[/yellow]")
        try:
            ratios = calculate_split_ratios(gpus)
            ratio_str = ", ".join(f"GPU {g.index}: {r:.1%}" for g, r in zip(gpus, ratios))
            console.print(f"[dim]Auto split ratios: {ratio_str}[/dim]")
        except Exception as e:
            console.print(f"[yellow]Could not calculate split: {e}[/yellow]")
    else:
        console.print(f"\n[yellow]{msg}[/yellow]")
        console.print("[dim]Single-GPU mode still works.[/dim]")

    # Show local models
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]
    local_models = discover_local_models(model_dir)
    if local_models:
        console.print(f"\n[bold]Local models ({model_dir}):[/bold]")
        for m in local_models:
            status = "[green]valid[/green]" if m["valid"] else "[red]invalid[/red]"
            console.print(f"  {m['filename']} ({m['size_gb']} GB) {status}")
    else:
        console.print(f"\n[dim]No local models. Run 'python src/main.py download' to get one.[/dim]")

    # Check llama-cpp-python
    try:
        import llama_cpp
        console.print(f"\n[green]llama-cpp-python: installed[/green]")
    except ImportError:
        console.print(f"\n[red]llama-cpp-python: NOT installed[/red]")
        console.print("[dim]Run setup_env.ps1 or: pip install llama-cpp-python "
                      "--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124[/dim]")


@cli.command(name="list")
def list_models():
    """List local and recommended models."""
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    local_models = discover_local_models(model_dir)
    if local_models:
        console.print("[bold]Local Models:[/bold]")
        for i, m in enumerate(local_models, 1):
            status = "" if m["valid"] else " [red](invalid)[/red]"
            console.print(f"  {i}. {m['filename']} ({m['size_gb']} GB){status}")
        console.print()

    console.print("[bold]Recommended Models for Download:[/bold]")
    print_recommended_models()

    console.print(
        "\n[dim]Download with: python src/main.py download <key>\n"
        "Or from any HF repo: python src/main.py download --repo <owner/model>[/dim]"
    )


@cli.command()
@click.argument("model_key", required=False)
@click.option("--repo", type=str, default=None, help="HuggingFace repo ID (e.g., 'TheBloke/model-GGUF').")
@click.option("--file", "filename", type=str, default=None, help="Specific filename in the repo.")
def download(model_key: str | None, repo: str | None, filename: str | None):
    """Download a model from HuggingFace Hub.

    MODEL_KEY: one of the recommended model keys (run 'list' to see them).
    Use --repo for arbitrary HuggingFace repos.
    """
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    if repo:
        # Download from arbitrary HuggingFace repo
        try:
            path = download_from_hf(repo, filename, model_dir)
            if path:
                console.print(f"[green]Downloaded to: {path}[/green]")
        except Exception as e:
            console.print(f"[red]Download failed: {e}[/red]")
    elif model_key:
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
              help="Temperature for generation (0.0-2.0).")
@click.option("--no-flash", is_flag=True, default=False,
              help="Disable Flash Attention.")
def run(model, ctx, split, temp, no_flash):
    """Load a model across GPUs and start an interactive chat."""
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    console.print(Panel(
        "[bold]GPU Splitter[/bold]\n[dim]Multi-GPU LLM Inference for Windows[/dim]",
        style="cyan",
    ))

    # 1. Detect GPUs
    gpus = _detect_and_show_gpus()
    if not gpus:
        return

    valid, msg = validate_multi_gpu(gpus, min_gpus=1)
    if not valid:
        console.print(f"[red]{msg}[/red]")
        return
    if msg:
        console.print(f"[yellow]{msg}[/yellow]")

    # 2. Select model
    model_path = _resolve_model(model, model_dir)
    if model_path is None:
        console.print("[yellow]No model selected. Exiting.[/yellow]")
        return

    # 3. Load model
    backend, gpu_split = _load_backend(model_path, gpus, config, ctx, split, no_flash)
    if backend is None:
        return

    # 4. Start chat
    from src.chat.interface import ChatInterface

    temperature = temp if temp is not None else config["generation"]["temperature"]
    if not 0.0 <= temperature <= 2.0:
        console.print(f"[yellow]Temperature {temperature} clamped to [0.0, 2.0][/yellow]")
        temperature = max(0.0, min(2.0, temperature))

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
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
    finally:
        backend.unload_model()


@cli.command()
@click.option("--model", "-m", type=click.Path(exists=False), default=None,
              help="Path to a .gguf model file.")
@click.option("--ctx", "-c", type=int, default=None,
              help="Context window size.")
@click.option("--split", "-s", type=str, default=None,
              help="Manual tensor split ratios.")
@click.option("--max-tokens", type=int, default=256,
              help="Max tokens per benchmark prompt (default: 256).")
@click.option("--runs", "-n", type=int, default=1,
              help="Number of runs per prompt for averaging.")
@click.option("--no-flash", is_flag=True, default=False,
              help="Disable Flash Attention.")
def benchmark(model, ctx, split, max_tokens, runs, no_flash):
    """Benchmark inference speed across GPUs."""
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    console.print(Panel("[bold]GPU Splitter Benchmark[/bold]", style="yellow"))

    gpus = _detect_and_show_gpus()
    if not gpus:
        return

    model_path = _resolve_model(model, model_dir)
    if model_path is None:
        return

    backend, gpu_split = _load_backend(model_path, gpus, config, ctx, split, no_flash)
    if backend is None:
        return

    from src.benchmark import run_benchmark

    try:
        results = run_benchmark(
            backend=backend,
            max_tokens=max_tokens,
            n_runs=runs,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Benchmark interrupted.[/yellow]")
    finally:
        backend.unload_model()


@cli.command()
@click.option("--model", "-m", type=click.Path(exists=False), default=None,
              help="Path to a .gguf model file.")
@click.option("--ctx", "-c", type=int, default=None,
              help="Context window size.")
@click.option("--split", "-s", type=str, default=None,
              help="Manual tensor split ratios.")
@click.option("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0).")
@click.option("--port", "-p", type=int, default=8000, help="Server port (default: 8000).")
@click.option("--no-flash", is_flag=True, default=False,
              help="Disable Flash Attention.")
def serve(model, ctx, split, host, port, no_flash):
    """Start an OpenAI-compatible API server.

    Exposes the model at http://host:port/v1/chat/completions.
    Compatible with any OpenAI client library.
    """
    config = load_config()
    model_dir = PROJECT_ROOT / config["model"]["default_dir"]

    console.print(Panel("[bold]GPU Splitter API Server[/bold]", style="cyan"))

    gpus = _detect_and_show_gpus()
    if not gpus:
        return

    model_path = _resolve_model(model, model_dir)
    if model_path is None:
        return

    backend, gpu_split = _load_backend(model_path, gpus, config, ctx, split, no_flash)
    if backend is None:
        return

    from src.api_server import run_server

    try:
        run_server(
            backend=backend,
            host=host,
            port=port,
            model_name=backend.model_name,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Server stopped.[/yellow]")
    finally:
        backend.unload_model()


if __name__ == "__main__":
    cli()
