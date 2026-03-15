"""Configuration management with YAML support."""

from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


def load_config(config_path: Path | None = None) -> dict:
    """Load configuration from YAML file, falling back to defaults."""
    defaults = {
        "model": {"default_dir": "models"},
        "gpu": {
            "auto_detect": True,
            "tensor_split": "auto",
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

    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH

    if config_path.exists():
        with open(config_path) as f:
            file_config = yaml.safe_load(f) or {}
        # Merge file config over defaults
        return _deep_merge(defaults, file_config)

    return defaults


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result
