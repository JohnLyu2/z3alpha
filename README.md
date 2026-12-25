**Z3alpha** synthesizes efficient Z3 strategies tailored to your problem set! See our [IJCAI'24 paper](https://arxiv.org/abs/2401.17159) and [extended journal paper](https://doi.org/10.1007/s00236-025-00495-x) for technical details.

Our tool is built on top of the [Z3 SMT solver](https://github.com/Z3Prover/z3).

Z3alpha has won multiple divisions at SMT-COMP in 2024, 2025, and 2026, including nonlinear integer and real arithmetic. See our [SMT-COMP results](#smt-comp-results) for highlights and official rankings.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Unix/macOS
pip install z3-solver
pip3 install -e .
```

Z3alpha requires a Z3 binary and runs benchmarks in parallel workers. Before running any synthesis or evaluation, specify machine-specific settings in `env_config.json` at the repo root — these control which Z3 binary is used and how many parallel workers are launched:

- `z3_path` — path to the Z3 binary (default: `z3` on `PATH`)
- `z3_version` — if set, the binary version is verified at startup
- `workers` — parallel benchmark evaluations per simulation (default: 4)
- `machine_name` — informational label for result logs

All fields are optional; missing fields use defaults.

## A Synthesis Example

A smoke-test configuration for QF\_NIA is provided at `data/smoke/configs/synthesis.json`, with benchmarks in `data/smoke/benchmarks/QF_NIA/`. Run it with:

```bash
python -m z3alpha.synthesize data/smoke/configs/synthesis.json
```

This runs Z3alpha on 10 QF_NIA benchmarks with 10 stage-1 MCTS simulations, 50 stage-2 simulations, and a 2-second per-benchmark timeout.

**Output files** (in `experiments/synthesis/out-<timestamp>/`):
- `linear_strategy_summary.csv` — per-strategy: simulation id, strategy string, `n_solved`, `par2_avg`, `par10_avg`
- `linear_strategy_per_benchmark.csv` — per-instance outcomes (`sat`/`unsat`/`timeout`/`error`, solve time)
- `linear_selected_strategies.csv` — shortlist of strategies passed to stage 2
- `synthesized_strategy.txt` — synthesized strategy string

## Reusing a strategy library

Discovery writes `strategy_library.jsonl` alongside the CSV files. Its header
records the solver version and binary hash, machine, workers, tactic menu,
search settings, timeout, and ordered training files with SHA-256 hashes.
Each subsequent line contains one strategy and its per-instance measurements
in discovery order. The library includes every evaluated strategy, including
those omitted from the portfolio.

To stop after discovery, run the following command.

```bash
cfg=data/smoke/configs/synthesis.json
python -m z3alpha.synthesize "$cfg" --stop-after discovery
```

Set `library` to the file in the output directory printed by the command.
Each invocation below creates a new output directory and reuses the same
measurements. The training files are still needed for probes and features.
To replay on another machine, change `train_dir` to the copied directory.
The relative paths, file contents, logic and timeout must match.

```bash
library="experiments/synthesis/out-<timestamp>/strategy_library.jsonl"
python -m z3alpha.synthesize "$cfg" --from-library "$library" --stop-after portfolio
python -m z3alpha.synthesize "$cfg" --from-library "$library" --stage2 single
python -m z3alpha.synthesize "$cfg" --from-library "$library" --stage2 branched-mcts
python -m z3alpha.synthesize "$cfg" --from-library "$library" --stage2 ml-selector
```

The smoke config illustrates the three independent sections. Original flat
configs using `mcts_sims`, `max_ln_strategies` and `branched_sims` still work.
Use only one form per section. Both MCTS stages accept their own `simulations`,
`c_uct` and `random_seed`. The ML selector uses the stage-two seed.

- `portfolio.objective` can be `solved` (default) or `par10`. Greedy selection
  starts with the best single strategy for this objective, breaking ties in
  discovery order. Each addition uses the best outcome per training instance
  across the portfolio.
- `portfolio.max_size` caps the number of strategies. Omit it for no cap.
  After the first strategy, each addition must improve the objective by a
  positive amount at least as large as `min_improvement` (default 0).
  Units are additional solves or seconds saved in mean PAR-10.
- `portfolio.json` records the source library hash, selection settings, ordered
  strategies and gains. `stage2.json` records the final method and settings.
  Single and branched synthesis write `synthesized_strategy.txt`. ML selection
  writes `selector.pkl`. The existing `--ml-selector` flag remains available.

## Tactic and Parameter Configuration

The tactic action space and the asscociated parameter search grids are defined in `z3alpha/tactics/logic_configs/`, one JSON file per SMT-LIB logic (e.g. `QF_NIA.json`). Each top-level key is a Z3 tactic name:

```json
"simplify": {
  "solver": false,
  "params": {
    "elim_and": { "default": "false", "values": ["true", "false"] },
    "hoist_mul": { "default": "false", "values": ["true", "false"] }
  }
},
"smt": { "solver": true }
```

- Tactics with `"solver": true` terminate a strategy (leaf nodes); others are preprocessing steps.
- `"params"` defines the parameter search grid: `"default"` is Z3's own default for that parameter (omitted from the synthesized strategy string if selected); `"values"` is the candidate set to explore.

Stage one defaults to `--search-mode layered-uct`. New tactic edges start at zero.
Parameter bandits are keyed by the tactic path and run only during tree traversal.
Random rollouts use default parameters. Both levels retain the maximum reward.

Use `--search-mode layered-puct` for the previous policy, which seeds new edges
with the rollout reward and tunes parameters during traversal and rollout.
The optional `--llm-prior` flag selects PUCT when no mode is specified.
Stage two retains its existing search policy.

Each search stage uses its own random generator. The CLI flags `--random-seed`
and `--c-uct` override only stage one. Configure stage two separately in JSON.
For identical evaluation results and priors, reordering tactics, parameter names,
or candidate values in JSON leaves rollouts and tie-breaking unchanged. Exact
ties are sampled uniformly. Changing the candidate set can change the trajectory
even with the same seed. Older runs used configuration order to break ties.

To add a new logic or extend an existing one, create or edit the corresponding file and run the validator to check tactic names, parameter names, and defaults against your Z3 binary:

```bash
python scripts/validate_logic_configs.py        # check
python scripts/validate_logic_configs.py --fix  # auto-correct defaults
```

## IJCAI-24 Reproduction

### Benchmarks

The scripts in `data/ijcai24/benchmarks/download_scripts/` will download all benchmark sets used in the paper into the `data/ijcai24/benchmarks/` directory. For example, to download the original FastSMT benchmarks for the experiments in Section 5.3, run:

```bash
./data/ijcai24/benchmarks/download_scripts/download_fastsmt_benchmarks.sh
```

### Z3alpha Strategy Synthesis

We provide configuration JSON files for the experiments in `data/ijcai24/configs/synthesis/`. When under the repository root, run the following command with the corresponding configuration file. 

For example, to synthesize a strategy for *leipzig*, run:

```bash
python -m z3alpha.synthesize data/ijcai24/configs/synthesis/leipzig.json
```

Before running the script, ensure to adjust the JSON configuration file to match your computer's specifications.

### Evaluation

We provide the script `scripts/eval_solvers.py` for evaluating solvers and strategies. Sample configuration files for evaluating our synthesized strategies are provided in `data/ijcai24/configs/eval`. For example, to evaluate all solvers on the *leipzig* test, run:

```bash
python scripts/eval_solvers.py data/ijcai24/configs/eval/leipzig.json
```

Each evaluation creates a fresh run directory under `res_dir` with resolved settings, per-instance results, and mean PAR scores. See the [evaluation recipe format](data/ijcai24/configs/eval/README.md).

Search and evaluation share per-instance solver measurements in
`$XDG_CACHE_HOME/z3alpha/measurements.sqlite3` (by default under `~/.cache`).
Matching rows reuse the original status and wall time. The key includes the host,
solver path and executable digest, arguments, timeout, worker count, strategy
text, and benchmark path and content digest. Each search still counts every
distinct strategy it discovers. Set `Z3ALPHA_RESULT_CACHE` to a database path
to isolate a comparison, or to `off` to collect fresh timings. Use a separate
database if external solver dependencies or machine conditions change.




## SMT-COMP Results

Z3alpha competed in the Single Query Track in 2024, 2025, and 2026. The table highlights its division wins under the Sequential Performance scoring scheme; the official results also list other scoring schemes and full rankings.

| Year | Sequential Performance division wins | Official results |
| --- | --- | --- |
| 2024 | QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2024](https://smt-comp.github.io/2024/results/results-single-query/) |
| 2025 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2025](https://smt-comp.github.io/2025/results/results-single-query/) |
| 2026 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2026](https://smt-comp.github.io/2026/results/results-single-query/) |

Additional wins include UNSAT Performance in QF_Datatypes (2024), SAT Performance in QF_LinearIntArith (2024 and 2025), and UNSAT Performance in QF_Equality_NonLinearArith (2026).

## License
Z3alpha is licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).


### Citing this Work

**IJCAI'24 (conference):**
```bibtex
@inproceedings{z3alpha_ijcai2024,
  title     = {Layered and Staged Monte Carlo Tree Search for SMT Strategy Synthesis},
  author    = {Lu, Zhengyang and Siemer, Stefan and Jha, Piyush and Day, Joel and Manea, Florin and Ganesh, Vijay},
  booktitle = {Proceedings of the Thirty-Third International Joint Conference on
               Artificial Intelligence, {IJCAI-24}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  editor    = {Kate Larson},
  pages     = {1907--1915},
  year      = {2024},
  month     = {8},
  note      = {Main Track},
  doi       = {10.24963/ijcai.2024/211},
  url       = {https://doi.org/10.24963/ijcai.2024/211},
}
```

**Acta Informatica (journal, 2025):**
```bibtex
@article{z3alpha_acta_informatica_2025,
  title   = {Novel tree-search method for synthesizing SMT strategies},
  author  = {Lu, Zhengyang John and Day, Joel and Jha, Piyush and Sarnighausen-Cahn, Paul and Siemer, Stefan and Manea, Florin and Ganesh, Vijay},
  journal = {Acta Informatica},
  volume  = {62},
  number  = {3},
  pages   = {28},
  year    = {2025},
  doi     = {10.1007/s00236-025-00495-x},
  url     = {https://doi.org/10.1007/s00236-025-00495-x},
}
```

