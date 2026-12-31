"""Run directories and reports shared by synthesis and evaluation."""

from dataclasses import asdict
from datetime import datetime, timezone
from itertools import count
import json
from pathlib import Path

from z3alpha.strategy.library import StrategyLibrary

LIBRARY = Path("discovery/library.jsonl")
STRATEGY = "strategy.txt"


def create_run_dir(parent: Path) -> Path:
    """Create a UTC run directory, numbering additional runs in the same second."""
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    for index in count():
        folder = parent / (stamp if index == 0 else f"{stamp}_{index:03d}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def discovery_summary(library: StrategyLibrary, reused: bool, elapsed: float) -> dict:
    covered = set()
    best = 0
    for rows in library.results.values():
        solved = {i for i, row in enumerate(rows) if row[0]}
        best = max(best, len(solved))
        covered.update(solved)
    return {
        "logic": library.logic,
        "z3_version": library.provenance.get("solver_version"),
        "training_instances": len(library.benchmarks),
        "timeout": library.timeout,
        "stage1": {
            "reused": reused,
            "simulations": library.provenance.get("search", {}).get("sim_num"),
            "distinct_strategies": len(library.results),
            "best_single_solved": best,
            "any_strategy_solved": len(covered),
            "elapsed_seconds": 0 if reused else elapsed,
        },
    }


def save_settings(folder, experiment, library, env, from_library, stop_after):
    """Use the library's actual discovery settings, including CLI overrides."""
    provenance = library.provenance
    search = dict(provenance.get("search", {}))
    if search:
        search["simulations"] = search.pop("sim_num")
        search["algorithm"] = search.pop("search_mode")
    config = asdict(experiment)
    config.update(
        stage1=search,
        environment=asdict(env) if from_library is None else None,
        solver={k: provenance.get(k) for k in (
            "solver_path", "solver_version", "solver_sha256", "machine", "workers"
        )},
        from_library=str(Path(from_library).resolve()) if from_library is not None else None,
        stop_after=stop_after,
    )
    write_json(folder / "config.json", config)
