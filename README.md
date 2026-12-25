# Z3-alpha

**Z3-alpha** synthesizes Z3 strategies for a collection of SMT instances.
See the [IJCAI 2024 paper](https://arxiv.org/abs/2401.17159) and
[extended journal paper](https://doi.org/10.1007/s00236-025-00495-x) for the algorithms.

Z3-alpha has won multiple divisions at SMT-COMP in 2024, 2025, and 2026, including nonlinear integer and real arithmetic. See our [SMT-COMP results](#smt-comp-results) for highlights and official rankings.

## How Z3-alpha works

1. **Discover linear strategies.** Layered Monte Carlo tree search uses UCT to
   choose tactics and separate bandits to tune their parameters. Z3 evaluates
   each completed strategy on the training instances.
2. **Select a portfolio.** Greedy selection starts with the best single strategy
   and adds strategies that improve the portfolio on the training set.
3. **Synthesize a branched strategy.** Stage two searches for conditions and
   time limits that combine the selected strategies. It scores candidates
   using benchmark probes and the measurements from stage one.

## Setup

```bash
python -m venv venv
source venv/bin/activate  # Unix/macOS
python -m pip install "z3-solver==4.16.0.0" -e .
z3 --version
```

The example uses Z3 4.16.0, matching the supplied [machine settings](env_config.json).
If you use another installation, update the following fields as needed.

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

This runs Z3-alpha on 10 QF_NIA benchmarks with 10 stage-1 MCTS simulations, 50 stage-2 simulations, and a 2-second per-benchmark timeout.

Open `synthesized_strategy.txt` in the printed output directory to see the
final strategy. Keep `strategy_library.jsonl` to reuse the training results.

## Guides

- [Configure synthesis and portfolio selection](docs/synthesis.md)
- [Reuse a strategy library](docs/synthesis.md#reusing-a-strategy-library)
- [Configure tactics and parameter values](z3alpha/tactics/logic_configs/README.md)
- [Evaluate solvers and synthesized strategies](data/ijcai24/configs/eval/README.md)
- [Find datasets and example configurations](data/README.md)

## IJCAI-24 Reproduction

### Benchmarks

The scripts in `data/ijcai24/benchmarks/download_scripts/` will download all benchmark sets used in the paper into the `data/ijcai24/benchmarks/` directory. For example, to download the original FastSMT benchmarks for the experiments in Section 5.3, run:

```bash
./data/ijcai24/benchmarks/download_scripts/download_fastsmt_benchmarks.sh
```

### Z3-alpha Strategy Synthesis

After downloading the benchmarks, run a [synthesis configuration](data/ijcai24/configs/synthesis/)
from the repository root. For example, use this command for Leipzig.

```bash
python -m z3alpha.synthesize data/ijcai24/configs/synthesis/leipzig.json
```

### Evaluation

We provide the script `scripts/eval_solvers.py` for evaluating solvers and strategies. Sample configuration files for evaluating our synthesized strategies are provided in `data/ijcai24/configs/eval`. For example, to evaluate all solvers on the *leipzig* test, run:

```bash
python scripts/eval_solvers.py data/ijcai24/configs/eval/leipzig.json
```

Each evaluation creates a fresh run directory under `res_dir` with resolved settings, per-instance results, and mean PAR scores. See the [evaluation recipe format](data/ijcai24/configs/eval/README.md).

Synthesis and evaluation share a [measurement cache](docs/synthesis.md#measurement-cache).
Set `Z3ALPHA_RESULT_CACHE=off` to collect fresh timings.

## SMT-COMP Results

Z3-alpha competed in the Single Query Track in 2024, 2025, and 2026. The table highlights its division wins under the Sequential Performance scoring scheme; the official results also list other scoring schemes and full rankings.

| Year | Sequential Performance division wins | Official results |
| --- | --- | --- |
| 2024 | QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2024](https://smt-comp.github.io/2024/results/results-single-query/) |
| 2025 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2025](https://smt-comp.github.io/2025/results/results-single-query/) |
| 2026 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2026](https://smt-comp.github.io/2026/results/results-single-query/) |

Additional wins include UNSAT Performance in QF_Datatypes (2024), SAT Performance in QF_LinearIntArith (2024 and 2025), and UNSAT Performance in QF_Equality_NonLinearArith (2026).

## License
Z3-alpha is licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).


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

