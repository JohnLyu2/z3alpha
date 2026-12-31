"""Discover, measure and persist linear strategies."""

from dataclasses import asdict, replace
from pathlib import Path
import shutil
import socket
import subprocess

from z3alpha.config import SynthesisRun
from z3alpha.config.env import EnvConfig, check_z3_version
from z3alpha.evaluation.cache import file_digest
from z3alpha.outputs import LIBRARY
from z3alpha.stage1.search import LinearStrategySearchRun
from z3alpha.strategy.library import StrategyLibrary
from z3alpha.tactics.logic_config import load_logic_config
from z3alpha.utils import create_benchmark_list


def discover(run: SynthesisRun, folder: Path, env: EnvConfig) -> StrategyLibrary:
    exp = run.experiment
    binary = shutil.which(exp.z3path or env.z3_path or "z3")
    if not binary:
        raise FileNotFoundError("Z3 executable not found")
    check_z3_version(replace(env, z3_path=binary))
    paths = create_benchmark_list([exp.train_dir])
    if not paths:
        raise ValueError("No training benchmarks found")
    menu = load_logic_config(exp.logic, exp.logic_config_dir, snapshot_dir=folder)
    settings = asdict(run.mcts)
    if settings["llm_prior"]:
        # A custom endpoint can contain credentials or query parameters.
        settings["llm_prior"].pop("base_url", None)
    provenance = dict(
        solver_version=subprocess.check_output([binary, "--version"], text=True).strip(),
        solver_path=binary, solver_sha256=file_digest(binary), machine=env.machine_name or socket.gethostname(),
        workers=env.workers, search=settings, reward=exp.value_type, menu=menu,
    )
    search = LinearStrategySearchRun(run.mcts, paths, exp.logic, binary, exp.value_type,
                                     folder, batch_size=env.workers, logic_config=menu)
    search.start()
    library = StrategyLibrary(exp.logic, exp.timeout, paths, search.res_database, provenance)
    library.save(folder / LIBRARY, exp.train_dir)
    return library
