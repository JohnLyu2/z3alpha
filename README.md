# Z3-alpha

**Z3-alpha automatically synthesizes effective Z3 strategies tailored to your SMT problems.**

Give Z3-alpha a collection of representative SMT-LIB problems. It tries different
combinations of Z3 tactics and parameter settings to find a strategy that can
solve more problems or solve them faster. You can use the resulting strategy
directly with Z3 on new problems.

Z3-alpha has won multiple divisions at [SMT-COMP](#smt-comp-results) in 2024,
2025, and 2026, including nonlinear integer and real arithmetic.

For technical details, see our [IJCAI 2024 paper](https://arxiv.org/abs/2401.17159)
and [extended journal paper](https://doi.org/10.1007/s00236-025-00495-x).

## Installation

Use Python 3.10 or later. On Linux or macOS, run

```bash
git clone https://github.com/JohnLyu2/z3alpha.git
cd z3alpha
python -m venv venv
source venv/bin/activate
python -m pip install "z3-solver==4.16.0.0" -e .
```

## Quick start

Synthesize a Z3 strategy using the ten included [example problems](examples/quickstart/benchmarks/QF_NIA/).

```bash
z3alpha-synthesize examples/quickstart/synthesis.json --output strategy.txt
```

Use the synthesized strategy to solve a [new problem](examples/quickstart/problem.smt2).

```bash
z3 "tactic.default_tactic=$(cat strategy.txt)" examples/quickstart/problem.smt2
```

Z3 should print `sat`.

## Using Z3-alpha on your own problems

Put representative `.smt2` files in a training directory and copy the
[example configuration](examples/quickstart/synthesis.json).

```bash
cp examples/quickstart/synthesis.json my-config.json
```

Edit these fields in `my-config.json`.

| Field | What to set |
| --- | --- |
| `logic` | The SMT-LIB logic of your problems, such as `QF_NIA` |
| `train_dir` | The directory containing your training problems. Keep test files outside it. |
| `timeout` | The time limit in seconds for each solver attempt on one problem |

Run Z3-alpha with your configuration.

```bash
z3alpha-synthesize my-config.json --output my-strategy.txt
```

In the Z3 command above, replace `strategy.txt` with `my-strategy.txt` and
the example problem with your own `.smt2` file.

See the [synthesis guide](docs/synthesis.md) to adjust the search budget and parallelism.

## Documentation

- [Strategy synthesis](docs/synthesis.md) — Prepare training problems, set search budgets and use the resulting strategy.
- [Evaluating synthesized strategies](docs/evaluation.md) — Compare your strategy against default Z3 on a separate test set.
- [Tactic and parameter configuration](docs/tactics.md) — Choose which tactics and parameter values Z3-alpha can try for each logic.
- [Reproducing the IJCAI-24 experiments](artifacts/ijcai24/README.md) — Set up the paper’s benchmarks and run synthesis and evaluation.

## SMT-COMP Results

Z3-alpha competed in the Single Query Track in 2024, 2025, and 2026. The table highlights its division wins under the Sequential Performance scoring scheme; the official results also list other scoring schemes and full rankings.

| Year | Sequential Performance division wins | Official results |
| --- | --- | --- |
| 2024 | QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2024](https://smt-comp.github.io/2024/results/results-single-query/) |
| 2025 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2025](https://smt-comp.github.io/2025/results/results-single-query/) |
| 2026 | Arith, QF_NonLinearIntArith, QF_NonLinearRealArith | [SMT-COMP 2026](https://smt-comp.github.io/2026/results/results-single-query/) |

Additional wins include UNSAT Performance in QF_Datatypes (2024), SAT Performance in QF_LinearIntArith (2024 and 2025), and UNSAT Performance in QF_Equality_NonLinearArith (2026).

## Citation

**IJCAI 2024**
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

**Acta Informatica 2025**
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

## License

Z3-alpha is licensed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).
