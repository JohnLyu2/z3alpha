"""Run a paper experiment from benchmark preparation through held-out evaluation."""

import argparse
import json
from pathlib import Path
import sys
import tarfile

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from artifacts.ijcai24.benchmarks import prepare
from scripts.eval_solvers import evaluate
from z3alpha.config import SynthesisRun, parse_experiment_config, resolve_mcts_config, setup_logging
from z3alpha.config.env import load_env_config
from z3alpha.outputs import STRATEGY, create_run_dir
from z3alpha.synthesize import synthesize

CONFIG = Path(__file__).resolve().parent / "configs"
RESULTS = Path("experiments/ijcai24")
EXPERIMENTS = json.loads((CONFIG / "experiments.json").read_text())


def synthesis_run(spec, dataset):
    settings = json.loads((CONFIG / "synthesis.json").read_text())
    settings.update(logic=spec["logic"], train_dir=str(dataset / "train"))
    if "logic_config_dir" in spec:
        settings["logic_config_dir"] = str(CONFIG / spec["logic_config_dir"])
    experiment = parse_experiment_config(settings)
    defaults = argparse.Namespace(c_uct=None, random_seed=None)
    return SynthesisRun(experiment, resolve_mcts_config(defaults, experiment))


def latest_run(parent):
    for strategy in sorted(parent.glob(f"*/synthesis/{STRATEGY}"), reverse=True):
        if strategy.with_name("summary.json").is_file():
            return strategy.parents[1]
    raise ValueError(f"No completed synthesis under {parent}")


def reproduce(name, *, prepare_only=False, evaluate_only=False):
    spec = EXPERIMENTS[name]
    parent = RESULTS / name
    if evaluate_only:
        run = latest_run(parent)
    dataset = prepare(spec)
    if prepare_only:
        return dataset

    env = load_env_config()
    if not evaluate_only:
        run = create_run_dir(parent)
        folder = run / "synthesis"
        folder.mkdir()
        print(f"Run directory: {run}", flush=True)
        synthesize(synthesis_run(spec, dataset), folder, env)

    strategy = run / "synthesis" / STRATEGY
    print(f"Using strategy: {strategy}", flush=True)
    for timeout in spec.get("timeouts", [10]):
        output = run / "evaluation"
        if "timeouts" in spec:
            output /= f"{timeout}s"
        result = evaluate({
            "solvers": {"z3": {}, "z3alpha": {"strategy_file": str(strategy)}},
            "timeout": timeout,
            "eval_dir": str(dataset / "test"),
            "res_dir": str(output),
        }, env)
        print(f"Results at {timeout}s: {result}")
        print((result / "summary.csv").read_text(), flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Prepare and check the dataset only")
    mode.add_argument("--evaluate-only", action="store_true", help="Evaluate the latest completed synthesis")
    args = parser.parse_args()
    setup_logging()
    try:
        reproduce(args.experiment, prepare_only=args.prepare_only, evaluate_only=args.evaluate_only)
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as error:
        parser.exit(1, f"Reproduction failed: {error}\n")


if __name__ == "__main__":
    main()
