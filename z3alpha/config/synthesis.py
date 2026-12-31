"""Experiment JSON (``ExperimentConfig``), MCTS/seed defaults, CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Protocol, runtime_checkable

from z3alpha.stage1.llm_prior import LLMPriorConfig
from z3alpha.stage1.param_selection import DEFAULT_PARAM_C_UCB, ParamSelectionConfig

DEFAULT_C_UCT = 0.5
DEFAULT_RANDOM_SEED = 0
DEFAULT_IS_MEAN = False


@dataclass(frozen=True)
class MctsConfig:
    """Resolved stage-one search settings.

    ``is_mean`` toggles between max-based and mean-based value-estimate
    updates; default ``False`` (max) keeps the prior behavior. Flip to
    ``True`` to use running-mean estimates instead of running-max.

    ``llm_prior`` is optional; when set and enabled, stage-1 MCTS uses LLM
    scores as PUCT priors (see :class:`z3alpha.stage1.llm_prior.LLMPriorConfig`).
    """

    sim_num: int
    timeout: int
    c_uct: float
    random_seed: int
    is_mean: bool = DEFAULT_IS_MEAN
    llm_prior: LLMPriorConfig | None = None
    param_selector: ParamSelectionConfig | None = None
    search_mode: str = "layered-uct"

    def __post_init__(self):
        if self.search_mode not in {"layered-uct", "layered-puct"}:
            raise ValueError("Unknown stage-one search mode")
        if self.search_mode == "layered-uct":
            if self.is_mean or (self.llm_prior and self.llm_prior.enabled):
                raise ValueError("Layered UCT requires maximum backup and no priors")
            if self.param_selector is not None and not self.param_selector.enabled:
                raise ValueError("Layered UCT requires parameter selection")


@dataclass(frozen=True)
class Stage1Config:
    simulations: int
    algorithm: str = "layered-uct"
    c_uct: float = DEFAULT_C_UCT
    random_seed: int = DEFAULT_RANDOM_SEED


@dataclass(frozen=True)
class PortfolioConfig:
    max_size: int | None = None
    objective: str = "solved"
    min_improvement: float = 0

    def __post_init__(self):
        if self.max_size is not None and (type(self.max_size) is not int or self.max_size < 1):
            raise ValueError("portfolio.max_size must be a positive integer or null")
        if self.objective not in ("solved", "par10"):
            raise ValueError("portfolio.objective must be solved or par10")
        if not math.isfinite(self.min_improvement) or self.min_improvement < 0:
            raise ValueError("portfolio.min_improvement must be finite and nonnegative")


@dataclass(frozen=True)
class Stage2Config:
    simulations: int | None = None
    algorithm: str = "branched-mcts"
    c_uct: float = DEFAULT_C_UCT
    random_seed: int = DEFAULT_RANDOM_SEED
    max_if_depth: int = 3
    timeouts: tuple[int, ...] = (2, 8, 32, 128, 512)
    probes: tuple[str, ...] = ("num-consts", "num-exprs", "size")
    percentiles: tuple[int, ...] = (90, 70, 50)

    def __post_init__(self):
        if type(self.max_if_depth) is not int or self.max_if_depth < 0:
            raise ValueError("Expected nonnegative stage2.max_if_depth")
        for name in ("timeouts", "probes", "percentiles"):
            values = getattr(self, name)
            if not isinstance(values, (list, tuple)) or len(set(values)) != len(values):
                raise ValueError(f"Expected distinct stage2.{name} entries")
            object.__setattr__(self, name, tuple(values))
        if any(type(t) is not int or t <= 0 for t in self.timeouts):
            raise ValueError("Expected positive integer stage2.timeouts")
        if self.max_if_depth and (not self.probes or not self.percentiles):
            raise ValueError("Conditional branching requires probes and percentiles")
        if any(p not in ("num-consts", "num-exprs", "size") for p in self.probes):
            raise ValueError("Unknown stage2 probe")
        if any(type(p) is not int or not 0 < p < 100 for p in self.percentiles):
            raise ValueError("Expected integer stage2.percentiles between 1 and 99")
        if self.algorithm not in ("branched-mcts", "ml-selector", "single"):
            raise ValueError("Unknown stage2.algorithm")
        if self.algorithm == "branched-mcts" and self.simulations is None:
            raise ValueError("Branched MCTS requires stage2.simulations")


@dataclass(frozen=True)
class ExperimentConfig:
    logic: str
    train_dir: str
    timeout: int
    stage1: Stage1Config
    stage2: Stage2Config
    portfolio: PortfolioConfig = PortfolioConfig()
    value_type: str = "par10"
    z3path: str | None = None
    parent_log_dir: str | None = None
    log_level: str | None = None
    logic_config_dir: str | None = None


@dataclass(frozen=True)
class SynthesisRun:
    experiment: ExperimentConfig
    mcts: MctsConfig


def parse_experiment_config(raw: dict[str, Any]) -> ExperimentConfig:
    data = dict(raw)
    if extra := data.keys() - {f.name for f in fields(ExperimentConfig)}:
        raise ValueError(f"Unknown key(s) in experiment JSON: {sorted(extra)}")
    try:
        data["stage1"] = Stage1Config(**data.get("stage1", {}))
        data["stage2"] = Stage2Config(**data.get("stage2", {}))
        data["portfolio"] = PortfolioConfig(**data.get("portfolio", {}))
        config = ExperimentConfig(**data)
    except TypeError as exc:
        raise ValueError(f"Invalid experiment configuration: {exc}") from exc
    if config.stage1.algorithm not in ("layered-uct", "layered-puct"):
        raise ValueError("Unknown stage1.algorithm")
    for stage in (config.stage1, config.stage2):
        if stage.simulations is not None and (type(stage.simulations) is not int or stage.simulations < 1):
            raise ValueError("simulations must be a positive integer")
        if not math.isfinite(stage.c_uct) or stage.c_uct < 0 or type(stage.random_seed) is not int:
            raise ValueError("Expected nonnegative finite c_uct and integer random_seed")
    if config.stage1.simulations is None or type(config.timeout) is not int or config.timeout <= 0:
        raise ValueError("Stage one requires simulations and a positive integer timeout")
    return config


@runtime_checkable
class MctsCliArgs(Protocol):
    c_uct: float | None
    random_seed: int | None


def resolve_mcts_config(args: MctsCliArgs, experiment: ExperimentConfig) -> MctsConfig:
    """Resolve stage-one options independently of stage two."""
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
        sim_num=experiment.stage1.simulations,
        timeout=experiment.timeout,
        c_uct=experiment.stage1.c_uct if args.c_uct is None else args.c_uct,
        random_seed=experiment.stage1.random_seed if args.random_seed is None else args.random_seed,
        is_mean=DEFAULT_IS_MEAN,
        search_mode=getattr(args, "search_mode", None) or ("layered-puct" if llm_prior else experiment.stage1.algorithm),
        llm_prior=llm_prior,
        param_selector=param_selector,
    )
