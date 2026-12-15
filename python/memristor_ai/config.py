"""Configuration loading and path helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "experiment.json"


class Config(dict):
    """Dictionary with attribute access and recursive wrapping."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _merge(base: dict, overrides: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if overrides:
        raw = _merge(raw, overrides)
    cfg = _wrap(raw)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def cfg_to_plain(cfg: Config | dict) -> dict:
    """Return a JSON-serialisable plain dict without private helper keys."""

    def convert(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: convert(v) for k, v in value.items() if not str(k).startswith("_")}
        if isinstance(value, list):
            return [convert(v) for v in value]
        return value

    return convert(cfg)


def project_path(cfg: Config, key: str | tuple[str, ...] | str) -> Path:
    """Resolve a configured path relative to the project root."""

    if isinstance(key, str):
        value = cfg.paths[key]
    else:
        value = cfg
        for part in key:
            value = value[part]
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def deviation_std(level_pct: float, mode: str) -> tuple[float, float]:
    """Convert a listed deviation percentage to (read_sd, device_sd)."""

    sd = float(level_pct) / 100.0
    if mode == "read":
        return sd, 0.0
    if mode == "device":
        return 0.0, sd
    if mode == "both":
        return sd, sd
    if mode == "none":
        return 0.0, 0.0
    raise ValueError(f"Unknown deviation mode: {mode}")
