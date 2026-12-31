from dataclasses import asdict, replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import argparse
import logging
import json
from time import perf_counter

from z3alpha.config import (
    PortfolioConfig,
    Stage2Config,
    SynthesisRun,
    parse_experiment_config,
    resolve_mcts_config,
    setup_logging,
)
from z3alpha.config.env import load_env_config
from z3alpha.evaluation.cache import file_digest
from z3alpha.outputs import LIBRARY, STRATEGY, create_run_dir, discovery_summary, save_settings, write_json
from z3alpha.stage1.discovery import discover
from z3alpha.smt_select import train_pwc_selector
from z3alpha.stage2.search import run_branched_synthesis
from z3alpha.strategy.library import StrategyLibrary
from z3alpha.strategy.portfolio import Portfolio, select_portfolio

log = logging.getLogger(__name__)


def prepare_portfolio(library: StrategyLibrary, config: PortfolioConfig, folder: Path, source: Path) -> Portfolio:
    portfolio = select_portfolio(library, config)
    write_json(folder / "portfolio.json", {
        "library_sha256": file_digest(source),
        "config": asdict(config),
        "strategies": [s.to_json() for s in portfolio.strategies],
        "gains": portfolio.gains,
    })
    return portfolio


def fit_strategy(portfolio: Portfolio, config: Stage2Config, folder: Path, *, value_type="par10"):
    """Return the final artifact and its training metrics, if available."""
    if config.algorithm == "ml-selector":
        selector = train_pwc_selector(portfolio.matrix, random_seed=config.random_seed)
        selector.save(folder / "selector.pkl")
        return selector, {}
    if config.algorithm == "branched-mcts":
        strategy, solved = run_branched_synthesis(portfolio, config, folder, value_type)
        metrics = {"simulations": config.simulations, "estimated_solved": solved}
    else:
        strategy = portfolio.strategies[0]
        metrics = {"solved": int(portfolio.matrix.solved[0].sum())}
    (folder / STRATEGY).write_text(str(strategy))
    return strategy, metrics


def synthesize(run: SynthesisRun, folder: Path, env=None, *, from_library=None, stop_after=None):
    start = perf_counter()
    exp = run.experiment
    reused = from_library is not None
    source = Path(from_library) if reused else folder / LIBRARY
    if reused:
        library = StrategyLibrary.load(source, logic=exp.logic, timeout=exp.timeout,
                                       train_dir=exp.train_dir)
        log.info("Reusing %d strategies from %s", len(library.results), source)
    else:
        env = env or load_env_config()
        library = discover(run, folder, env)

    elapsed = perf_counter() - start
    summary = discovery_summary(library, reused, elapsed)
    if reused:
        summary["library_load_seconds"] = elapsed
    save_settings(folder, exp, library, env, from_library, stop_after)
    result = library
    if stop_after != "discovery":
        portfolio = prepare_portfolio(library, exp.portfolio, folder, source)
        result = portfolio
        summary["portfolio_size"] = len(portfolio.strategies)
        if stop_after != "portfolio":
            stage_start = perf_counter()
            result, metrics = fit_strategy(portfolio, exp.stage2, folder, value_type=exp.value_type)
            summary["stage2"] = {
                "algorithm": exp.stage2.algorithm,
                **metrics,
                "elapsed_seconds": perf_counter() - stage_start,
            }
    summary["total_elapsed_seconds"] = perf_counter() - start
    write_json(folder / "summary.json", summary)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "json_config", type=str, help="The experiment configuration file in json"
    )
    parser.add_argument(
        "--c-uct",
        type=float,
        default=None,
        help="Override stage-one exploration c (tactic tree; default: z3alpha.config.synthesis.DEFAULT_C_UCT)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        dest="random_seed",
        help="Override stage-one random seed (default: z3alpha.config.synthesis.DEFAULT_RANDOM_SEED)",
    )
    parser.add_argument(
        "--output", type=Path, metavar="FILE",
        help="Also save the final Z3 strategy to FILE (branched-mcts or single)",
    )
    parser.add_argument("--from-library", type=Path, help="Reuse a saved discovery/library.jsonl")
    parser.add_argument("--stop-after", choices=("discovery", "portfolio"))
    parser.add_argument("--stage2", choices=("branched-mcts", "ml-selector", "single"))
    parser.add_argument(
        "--search-mode", choices=("layered-uct", "layered-puct"),
        help="Stage-one policy (default: layered-uct, or layered-puct with --llm-prior)",
    )
    parser.add_argument(
        "--llm-prior",
        action="store_true",
        help="Use OpenAI Chat Completions to score legal tactics as PUCT priors (stage 1 only; needs OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="gpt-5.4-mini",
        help="OpenAI model id for --llm-prior (default: gpt-5.4-mini)",
    )
    parser.add_argument(
        "--llm-base-url",
        type=str,
        default=None,
        help="OpenAI API base URL for --llm-prior (default: https://api.openai.com/v1)",
    )
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        help="LLM HTTP timeout in seconds for --llm-prior (default: 30)",
    )
    parser.add_argument(
        "--llm-temperature",
        type=float,
        default=None,
        help="Sampling temperature for --llm-prior (default: 0)",
    )
    args = parser.parse_args()
    if args.from_library and args.stop_after == "discovery":
        parser.error("--from-library already supplies discovery results")

    with open(args.json_config, encoding="utf-8") as f:
        user = json.load(f)
    experiment = parse_experiment_config(user)
    if args.stage2:
        experiment = replace(experiment, stage2=replace(experiment.stage2, algorithm=args.stage2))
    if args.output:
        if args.stop_after or experiment.stage2.algorithm == "ml-selector":
            parser.error("--output requires a complete branched-mcts or single run")
        if args.output.is_dir():
            parser.error("--output must name a file")
        for source in (Path(args.json_config), args.from_library):
            if source and args.output.resolve() == source.resolve():
                parser.error("--output cannot overwrite the configuration or input library")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    mcts_config = resolve_mcts_config(args, experiment)
    run = SynthesisRun(experiment=experiment, mcts=mcts_config)

    level = run.experiment.log_level or "INFO"
    setup_logging(level=level)

    parent_dir = Path(
        run.experiment.parent_log_dir
        if run.experiment.parent_log_dir
        else "experiments/synthesis"
    )
    log_folder = create_run_dir(parent_dir)
    log.info("Output directory: %s", log_folder)
    synthesize(run, log_folder, from_library=args.from_library, stop_after=args.stop_after)
    if args.output:
        # Publish only the completed file, even if another process is reading it.
        with TemporaryDirectory(dir=args.output.parent) as temp:
            staged = Path(temp) / "strategy.txt"
            copyfile(log_folder / STRATEGY, staged)
            staged.replace(args.output)
        log.info("Saved strategy to %s", args.output)


if __name__ == "__main__":
    main()
