"""Experiment JSON (``ExperimentConfig``), MCTS/seed defaults, CLI overrides."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from typing import Any, Protocol, runtime_checkable

from z3alpha.mcts.llm_prior import LLMPriorConfig
from z3alpha.mcts.param_selection import DEFAULT_PARAM_C_UCB, ParamSelectionConfig
from z3alpha.mcts.run import DEFAULT_IS_MEAN, MctsConfig

# CLI / code defaults (experiment JSON does not set these; use --c-uct, --random-seed)
DEFAULT_C_UCT = 0.5
DEFAULT_RANDOM_SEED = 0


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment file; see :func:`parse_experiment_config` for the JSON schema."""

    logic: str
    train_dir: str
    timeout: int
    mcts_sims: int
    branched_sims: int
    max_ln_strategies: int | None = None
    value_type: str = "par10"
    z3path: str | None = None
    parent_log_dir: str | None = None
    log_level: str | None = None
    logic_config_dir: str | None = None


@dataclass(frozen=True)
class SynthesisRun:
    experiment: ExperimentConfig
    mcts: MctsConfig


def _allowed_keys() -> frozenset[str]:
    return frozenset(f.name for f in fields(ExperimentConfig))


def _required_keys() -> frozenset[str]:
    return frozenset(f.name for f in fields(ExperimentConfig) if f.default is MISSING)


def parse_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    """Reject unknown keys; require every field with no default."""
    allowed = _allowed_keys()
    if extra := (set(raw) - allowed):
        raise ValueError(
            f"Unknown key(s) in experiment JSON: {sorted(extra)}. Allowed: {sorted(allowed)}"
        )
    if missing := (_required_keys() - set(raw)):
        raise ValueError(
            f"Missing required key(s) in experiment JSON: {sorted(missing)}"
        )

    return ExperimentConfig(
        logic=raw["logic"],
        train_dir=raw["train_dir"],
        timeout=raw["timeout"],
        mcts_sims=raw["mcts_sims"],
        branched_sims=raw["branched_sims"],
        max_ln_strategies=raw.get("max_ln_strategies"),
        value_type=raw.get("value_type", "par10"),
        z3path=raw.get("z3path"),
        parent_log_dir=raw.get("parent_log_dir"),
        log_level=raw.get("log_level"),
        logic_config_dir=raw.get("logic_config_dir"),
    )


@runtime_checkable
class MctsCliArgs(Protocol):
    c_uct: float | None
    random_seed: int | None


def resolve_mcts_config(args: MctsCliArgs, experiment: ExperimentConfig) -> MctsConfig:
    """Build the linear-stage :class:`MctsConfig` from CLI overrides + experiment.

    Branched runs derive their own config by copying this one with a different
    ``sim_num`` (see :func:`z3alpha.stage2.search_runtime.run_branched_synthesis`).
    """
    llm_prior: LLMPriorConfig | None = None
    if getattr(args, "llm_prior", False):
        llm_prior = LLMPriorConfig(
            enabled=True,
            model=(getattr(args, "llm_model", None) or "gpt-5.4-mini"),
            base_url=(
                getattr(args, "llm_base_url", None) or "https://api.openai.com/v1"
            ),
            llm_timeout=(
                30.0
                if getattr(args, "llm_timeout", None) is None
                else float(args.llm_timeout)
            ),
            temperature=(
                0.0
                if getattr(args, "llm_temperature", None) is None
                else float(args.llm_temperature)
            ),
        )
    param_selector = ParamSelectionConfig()
    return MctsConfig(
        sim_num=experiment.mcts_sims,
        timeout=experiment.timeout,
        c_uct=DEFAULT_C_UCT if args.c_uct is None else args.c_uct,
        random_seed=DEFAULT_RANDOM_SEED if args.random_seed is None else args.random_seed,
        is_mean=DEFAULT_IS_MEAN,
        search_mode=getattr(args, "search_mode", None) or ("layered-puct" if llm_prior else "layered-uct"),
        llm_prior=llm_prior,
        param_selector=param_selector,
    )
