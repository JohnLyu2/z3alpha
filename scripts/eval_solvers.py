"""Evaluate one or more named solver configurations on the same benchmark set."""

import argparse
import csv
import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from z3alpha.config import setup_logging
from z3alpha.config.env import check_z3_version, load_env_config
from z3alpha.evaluation.solver import SolverEvaluator
from z3alpha.utils import create_benchmark_list, mean_par_n, solved_num

log = logging.getLogger(__name__)


def benchmark_paths(config):
    directory = config.get("eval_dir")
    listing = config.get("eval_list_file")
    if (directory is None) == (listing is None):
        raise ValueError("Specify exactly one of eval_dir or eval_list_file")
    if listing is None:
        root = Path(directory).resolve()
        if not root.is_dir():
            raise ValueError(f"Missing benchmark directory: {root}")
        paths = create_benchmark_list([str(root)])
    else:
        root = Path(config.get("benchmark_root", "."))
        paths = []
        for line in Path(listing).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                path = (root / line).resolve()
                if not path.is_file():
                    raise ValueError(f"Missing benchmark: {path}")
                paths.append(str(path))
        paths.sort()
    if not paths:
        raise ValueError("No benchmarks found")
    return paths


def evaluate(config, env):
    paths = benchmark_paths(config)
    timeout = config["timeout"]
    if timeout <= 0 or env.workers <= 0:
        raise ValueError("timeout and workers must be positive")
    targets = config["solvers"]
    if not targets:
        raise ValueError("Specify at least one solver")
    if any(target.get("solver", "z3") == "z3" for target in targets.values()):
        check_z3_version(env)

    resolved = {}
    for name, target in targets.items():
        if unknown := target.keys() - {"solver", "args", "strategy", "strategy_file"}:
            raise ValueError(f"Unknown options for {name}: {sorted(unknown)}")
        solver = target.get("solver", "z3")
        strategy = target.get("strategy")
        if "strategy_file" in target:
            if strategy is not None:
                raise ValueError(f"{name}: choose strategy or strategy_file")
            strategy = Path(target["strategy_file"]).read_text()
        args = target.get("args", [])
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(f"{name}: args must be a list of strings")
        resolved[name] = {
            "executable": (env.z3_path or "z3") if solver == "z3" else solver,
            "args": args,
            "strategy": strategy,
        }

    parent = Path(config["res_dir"])
    parent.mkdir(parents=True, exist_ok=True)
    prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
    run = Path(mkdtemp(dir=parent, prefix=prefix))
    (run / "run.json").write_text(json.dumps({
        "config": config, "environment": asdict(env), "solvers": resolved,
        "instances_total": len(paths),
    }, indent=2) + "\n")
    log.info("Evaluation directory: %s", run)
    with (run / "instances.csv").open("w", newline="") as detail, (
        run / "summary.csv"
    ).open("w", newline="") as summary:
        instances = csv.writer(detail)
        scores = csv.writer(summary)
        instances.writerow(["solver", "path", "solved", "time_s", "status"])
        scores.writerow(["solver", "solved", "instances_total", "par2_mean_s", "par10_mean_s"])
        for name, target in resolved.items():
            evaluator = SolverEvaluator(target["executable"], paths, timeout, env.workers,
                                        z3_extra_params=target["args"])
            def progress(completed, total, solved):
                if completed % max(1, min(50, total // 20)) == 0 or completed == total:
                    log.info("%s: %d/%d evaluated, %d solved", name, completed, total, solved)
            results = evaluator.evaluate(target["strategy"], progress_callback=progress)
            instances.writerows((name, path, *row) for path, row in zip(paths, results, strict=True))
            scores.writerow([name, solved_num(results), len(paths),
                             mean_par_n(results, 2, timeout),
                             mean_par_n(results, 10, timeout)])
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--env-config", type=Path, help="Machine configuration (default: env_config.json)")
    args = parser.parse_args()
    setup_logging()
    try:
        evaluate(json.loads(args.config.read_text()), load_env_config(args.env_config))
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
