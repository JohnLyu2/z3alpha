"""Load the configured linear tactic names, roles and parameter grids."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


_LOGIC_CONFIGS_DIR = Path(__file__).resolve().parent / "logic_configs"


def _parse(raw: dict) -> dict[str, Any]:
    """Parse a logic config JSON: ``{tactic_name: {"solver": bool, "params": {...}}}``,
    where each param entry is ``{"default": ..., "values": [...]}``.

    Both ``solver`` (default ``False``) and ``params`` (default ``{}``) are optional.
    """
    solver_tactics: list[str] = []
    preprocess_tactics: list[str] = []
    params: dict[str, dict[str, dict[str, Any]]] = {}
    for name, entry in raw.items():
        if entry.get("solver", False):
            solver_tactics.append(name)
        else:
            preprocess_tactics.append(name)
        if entry.get("params"):
            params[name] = entry["params"]
    return {
        "solver_tactics": solver_tactics,
        "preprocess_tactics": preprocess_tactics,
        "params": params,
    }


def load_logic_config(
    logic: str, config_dir: str | None = None, *, snapshot_dir: Path | None = None
) -> dict[str, Any]:
    path = _LOGIC_CONFIGS_DIR / f"{logic}.json"
    if config_dir and (override := Path(config_dir) / path.name).exists():
        path = override
    if not path.exists():
        raise FileNotFoundError(f"No logic config for {logic!r} (tried {path})")
    source = path.read_bytes()
    config = _parse(json.loads(source))
    if snapshot_dir is not None:
        (snapshot_dir / "tactics.json").write_bytes(source)
    return config
