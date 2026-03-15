"""Configuration management with YAML support and validation."""

from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"

# Centralized defaults (single source of truth)
DEFAULTS: dict[str, Any] = {
    "model": {
        "default_dir": "models",
    },
    "gpu": {
        "auto_detect": True,
        "tensor_split": "auto",
        # Reserved VRAM per GPU (MB):
        #   ~500 MB CUDA context/scratch buffers
        #   ~500-800 MB KV cache at 4096 context
        #   ~200-300 MB Windows display driver (GPU 0)
        "vram_reserve_mb": 1500,
    },
    "inference": {
        "backend": "llamacpp",
        "n_ctx": 4096,
        "n_batch": 512,
        "flash_attn": True,
    },
    "generation": {
        "max_tokens": 2048,
        "temperature": 0.7,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
    },
    "chat": {
        "system_prompt": "You are a helpful assistant.",
    },
}


def load_config(config_path: Path | None = None) -> dict:
    """Load configuration from YAML file, falling back to defaults.

    Config files can override any subset of the defaults.
    Missing keys use default values.
    """
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    if config_path.exists():
        try:
            with open(config_path) as f:
                file_config = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            from rich.console import Console
            Console().print(
                f"[yellow]Warning: Could not parse config file {config_path}: {e}\n"
                f"Using default configuration.[/yellow]"
            )
            return DEFAULTS.copy()

        return _deep_merge(DEFAULTS, file_config)

    return DEFAULTS.copy()


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base, preserving base keys not in override."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
