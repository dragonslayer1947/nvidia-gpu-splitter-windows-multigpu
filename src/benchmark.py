"""Benchmark module for measuring multi-GPU inference performance."""

import time

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from src.backends.base import InferenceBackend
from src.utils.vram import get_vram_usage, format_vram_status

console = Console()

# Standard prompts for benchmarking
BENCH_PROMPTS = {
    "short": "Explain what a GPU is in one sentence.",
    "medium": (
        "Write a detailed comparison between CUDA and OpenCL for deep learning workloads. "
        "Cover performance, ecosystem support, hardware compatibility, and ease of use."
    ),
    "long": (
        "Write a comprehensive tutorial on building a REST API with Python FastAPI. "
        "Include: project setup, database integration with SQLAlchemy, authentication "
        "with JWT tokens, CRUD endpoints, error handling, input validation with Pydantic, "
        "middleware for logging and CORS, testing with pytest, and deployment with Docker. "
        "Provide complete code examples for each section."
    ),
}


def run_benchmark(
    backend: InferenceBackend,
    prompts: dict[str, str] | None = None,
    max_tokens: int = 512,
    n_runs: int = 1,
) -> dict:
    """Run inference benchmarks and return detailed results.

    Args:
        backend: Loaded inference backend.
        prompts: Dict of {name: prompt_text}. Uses defaults if None.
        max_tokens: Max tokens to generate per prompt.
        n_runs: Number of runs per prompt (for averaging).

    Returns:
        Dict with benchmark results per prompt.
    """
    if prompts is None:
        prompts = BENCH_PROMPTS

    results = {}

    console.print(Panel("[bold]Running Benchmark[/bold]", style="yellow"))

    # Capture VRAM before
    try:
        vram_before = get_vram_usage()
        console.print(f"[dim]VRAM before: {format_vram_status(vram_before)}[/dim]")
    except Exception:
        vram_before = None

    for name, prompt in prompts.items():
        console.print(f"\n[cyan]Benchmark: {name}[/cyan] ({len(prompt)} chars)")

        run_results = []
        for run_idx in range(n_runs):
            if n_runs > 1:
                console.print(f"  [dim]Run {run_idx + 1}/{n_runs}...[/dim]")

            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]

            token_count = 0
            first_token_time = None
            start_time = time.time()

            for token in backend.chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,  # Deterministic for benchmarking
                stream=True,
            ):
                if first_token_time is None:
                    first_token_time = time.time()
                token_count += 1

            end_time = time.time()

            total_time = end_time - start_time
            ttft = (first_token_time - start_time) if first_token_time else 0
            gen_time = (end_time - first_token_time) if first_token_time else total_time
            tps = token_count / gen_time if gen_time > 0 else 0

            run_results.append({
                "tokens": token_count,
                "total_time": total_time,
                "ttft": ttft,
                "gen_time": gen_time,
                "tokens_per_sec": tps,
            })

            console.print(
                f"  [green]{token_count} tokens[/green] | "
                f"{tps:.1f} tok/s | "
                f"TTFT: {ttft:.2f}s | "
                f"Total: {total_time:.1f}s"
            )

        # Average results across runs
        avg_tps = sum(r["tokens_per_sec"] for r in run_results) / len(run_results)
        avg_ttft = sum(r["ttft"] for r in run_results) / len(run_results)
        avg_tokens = sum(r["tokens"] for r in run_results) / len(run_results)

        results[name] = {
            "runs": run_results,
            "avg_tokens_per_sec": avg_tps,
            "avg_ttft": avg_ttft,
            "avg_tokens": avg_tokens,
        }

    # Capture VRAM after
    try:
        vram_after = get_vram_usage()
        console.print(f"\n[dim]VRAM after: {format_vram_status(vram_after)}[/dim]")
    except Exception:
        vram_after = None

    # Print summary table
    console.print()
    summary = Table(title="Benchmark Results", border_style="green")
    summary.add_column("Prompt", style="cyan")
    summary.add_column("Avg Tokens", justify="right")
    summary.add_column("Avg tok/s", justify="right", style="green")
    summary.add_column("Avg TTFT", justify="right")
    summary.add_column("Runs", justify="right")

    for name, r in results.items():
        summary.add_row(
            name,
            f"{r['avg_tokens']:.0f}",
            f"{r['avg_tokens_per_sec']:.1f}",
            f"{r['avg_ttft']:.2f}s",
            str(n_runs),
        )

    console.print(summary)

    return results
