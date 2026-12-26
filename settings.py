"""Resolve local paths without opening any model weights or starting a worker."""
from __future__ import annotations

import json
import os
from pathlib import Path


ENV_KEYS = {
    "python": "H3_MLX_PYTHON",
    "model": "H3_MLX_MODEL_DIR",
    "encoder": "H3_MLX_ENCODER_DIR",
    "cache": "H3_MLX_CACHE_DIR",
}
DEFAULT_CONFIG = Path(__file__).absolute().with_name("h3_mlx.local.json")


def absolute_path(value: str, base: Path) -> Path:
    # Do NOT resolve the final symlink of a venv interpreter: invoking its
    # real target could bypass pyvenv.cfg and lose the installed H3 runtime.
    p = Path(value).expanduser()
    return Path(os.path.abspath(base / p if not p.is_absolute() else p))


def resolve_settings(environ=None, config_path=None, *, validate=True):
    env = os.environ if environ is None else environ
    path = absolute_path(
        str(config_path or env.get("H3_MLX_CONFIG") or DEFAULT_CONFIG),
        Path.cwd(),
    )
    values = {}
    if path.is_file():
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid H3 MLX config: {path} ({exc})") from exc
        if not isinstance(values, dict):
            raise ValueError("H3 MLX config must be a JSON object.")
        unknown = set(values) - set(ENV_KEYS)
        if unknown:
            raise ValueError("Unknown H3 MLX config keys: " + ", ".join(sorted(unknown)))
    elif config_path or env.get("H3_MLX_CONFIG"):
        raise FileNotFoundError(f"H3 MLX config not found: {path}")

    settings = {}
    for key, envkey in ENV_KEYS.items():
        value = env.get(envkey) if envkey in env else values.get(key)
        if value is None and key == "cache":
            value = str(Path.home() / ".cache" / "comfyui-h3-image-mlx")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Set {envkey} or '{key}' in {path}. "
                "See h3_mlx.example.json and README.md."
            )
        settings[key] = absolute_path(value, path.parent)
    if validate:
        if not settings["python"].is_file() or not os.access(settings["python"], os.X_OK):
            raise FileNotFoundError(f"H3 MLX Python executable not found: {settings['python']}")
        model, encoder, cache = settings["model"], settings["encoder"], settings["cache"]
        for required in (
            model / "pdd_config.json",
            model / "transformer" / "config.json",
            model / "vae" / "config.json",
            encoder / "config.json",
        ):
            if not required.is_file():
                raise FileNotFoundError(f"Missing H3 checkpoint component: {required}")
        if (model / "release.json").exists():
            raise ValueError("This adapter requires the original BF16 image checkpoint, not a packed/quantized release.")
        if cache.exists() and not cache.is_dir():
            raise NotADirectoryError(f"H3 MLX cache must be a directory: {cache}")
        # Resolve directories only when comparing. Never create a cache inside
        # a model tree or write temporary references alongside model weights.
        cache_real = cache.resolve()
        for directory in (model, encoder):
            directory_real = directory.resolve()
            if cache_real == directory_real or directory_real in cache_real.parents:
                raise ValueError("Use a separate H3 MLX cache directory outside the checkpoint folders.")
    return settings
