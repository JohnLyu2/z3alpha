# Synthesizing Z3 Strategies

Z3-alpha searches for a Z3 strategy that works well on a collection of
representative SMT problems. You can use the resulting strategy directly
with Z3 on new problems.

## 1. Getting started

After [installation](../README.md#installation), run these commands from
the repository root.

```bash
z3alpha-synthesize examples/quickstart/synthesis.json --output strategy.txt
z3 "tactic.default_tactic=$(cat strategy.txt)" examples/quickstart/problem.smt2
```

The first command trains on ten QF_NIA problems and saves the strategy to
`strategy.txt`. The second uses it on a separate problem. Z3 should print `sat`.

## 2. Preparing your benchmarks

Choose training problems that represent the workload you want to solve.
Reserve a separate test set to measure how well the strategy performs on
new problems.

```text
benchmarks/
├── train/
│   ├── problem1.smt2
│   └── problem2.smt2
└── test/
    ├── problem3.smt2
    └── problem4.smt2
```

Z3-alpha loads every `.smt2` file under `train_dir`, including files in
subdirectories. For this layout, set `train_dir` to `benchmarks/train`.
Pointing it at `benchmarks` would include the test problems.

## 3. Configuring synthesis

| File | Purpose |
| --- | --- |
| [synthesis.json](../examples/quickstart/synthesis.json) | Benchmarks, time limits and search budgets |
| [env_config.json](../env_config.json) | Z3 installation and parallelism on this machine |

### Synthesis configuration

For the directory layout above, save the following example as `my-config.json`.

```json
{
  "logic": "QF_NIA",
  "train_dir": "benchmarks/train",
  "timeout": 10,
  "stage1": {"simulations": 200},
  "stage2": {"simulations": 10000}
}
```

Run synthesis with

```bash
z3alpha-synthesize my-config.json --output strategy.txt
```

| Field | Description |
| --- | --- |
| `logic` | SMT-LIB logic that determines the available [tactics and parameters](tactics.md) |
| `train_dir` | Directory containing training problems |
| `timeout` | Time limit in seconds for each strategy on each problem |
| `stage1.simulations` | Search budget for discovering linear strategies |
| `stage2.simulations` | Search budget for combining those strategies |

### Choosing a search budget

**Stage 1** runs Z3 on the training problems to evaluate linear strategies.
A simulation can revisit a strategy, so the number of distinct strategies
may be smaller than the simulation budget.

**Stage 2** combines promising strategies using the measurements from Stage 1.
It can try many combinations without running Z3 again, so it typically allows
a larger simulation budget.

| Configuration | Stage 1 simulations | Stage 2 simulations |
| --- | ---: | ---: |
| [Quick start](../examples/quickstart/synthesis.json) | 10 | 50 |
| [IJCAI-24 and Acta Informatica experiments](../artifacts/ijcai24/README.md) | 800 | 300,000 |

### Parallelism and machine settings

Edit [env_config.json](../env_config.json) in the repository root to change
these settings.

| Field | Supplied value | Description |
| --- | --- | --- |
| `z3_path` | `z3` | Path to Z3 or its executable name on `PATH` |
| `z3_version` | `4.16.0` | Expected binary version, checked before discovery |
| `workers` | 4 | Maximum number of concurrent benchmark evaluations |
| `machine_name` | `my-machine` | Machine label recorded with the results |

Increasing `workers` can shorten Stage 1 when enough CPU and memory are available.

## 4. Understanding the results

### Using the synthesized strategy

**`strategy.txt` is the main output of Z3-alpha.** It contains the synthesized
strategy in Z3's tactic language. If you used `--output strategy.txt`, you can
apply it to a new problem with

```bash
z3 "tactic.default_tactic=$(cat strategy.txt)" problem.smt2
```

A successful run replaces any existing file at the requested output path.
Z3-alpha also keeps a copy in the run directory.

### Output directory

Each full synthesis run prints the path to its run directory.
Directory names use UTC, for example `2026-12-31_10-30-00`.

```text
experiments/synthesis/<timestamp>/
├── strategy.txt
├── summary.json
├── config.json
├── tactics.json
├── portfolio.json
├── discovery/
│   ├── library.jsonl
│   ├── strategies.csv
│   └── measurements.csv
└── logs/
    ├── stage1.log
    └── stage2.log
```

| File | Contents |
| --- | --- |
| **`strategy.txt`** | **Final synthesized Z3 strategy** |
| `summary.json` | Training results and elapsed times |
| `config.json` | Resolved synthesis configuration |
| `tactics.json` | Available tactics and parameters during search |
| `portfolio.json` | Selected linear strategies and their contributions to the portfolio |
| `discovery/library.jsonl` | Reusable library of discovered linear strategies and their measurements |
| `discovery/strategies.csv` | Performance summary of each discovered linear strategy |
| `discovery/measurements.csv` | Solver outcomes and runtimes for each strategy and benchmark |
| `logs/` | Detailed search logs for both stages |

`summary.json` reports how many training problems the best linear strategy
solved, how many at least one discovered linear strategy solved, and how many
the final synthesized strategy is expected to solve.

Stage 2 estimates may differ from actual execution.
[Evaluate the synthesized strategy](evaluation.md) on a separate test set to
measure its performance on new problems.

## 5. Advanced configuration

### Search parameters

You can set these fields independently in `stage1` and `stage2`.

| Field | Default | Description |
| --- | ---: | --- |
| `random_seed` | 0 | Controls random choices during search |
| `c_uct` | 0.5 | Higher values encourage exploration of less visited choices |

### Portfolio construction

Before Stage 2, Z3-alpha selects a subset of the linear strategies discovered during
Stage 1. By default, it starts with the strategy that solves the most training
instances. It then adds the strategy that solves the most additional instances.

The optional `portfolio` section controls when selection stops.

| Field | Default | Description |
| --- | --- | --- |
| `max_size` | Unlimited | Maximum number of selected strategies |
| `min_improvement` | 0 | Minimum additional instances solved by each subsequent strategy |

Each addition must improve the portfolio even when the threshold is zero.
Ties follow discovery order.

### Conditional branching and timeout scheduling

These optional fields in `stage2` control how Z3-alpha combines strategies.

| Field | Default | Description |
| --- | --- | --- |
| `max_if_depth` | 3 | Maximum nesting depth of conditional branches. Zero disables branching on probes. |
| `timeouts` | `[2, 8, 32, 128, 512]` | Candidate time limits in seconds for individual attempts. An empty list disables scheduling. |
| `probes` | `["num-consts", "num-exprs", "size"]` | Properties of the input that Z3 can use to choose a branch |
| `percentiles` | `[90, 70, 50]` | Percentiles of training probe values used as branching thresholds |

### Reusing a strategy library

You can try different Stage 2 settings without repeating Stage 1. Use
`discovery/library.jsonl` from a completed run or stop after discovery.

```bash
z3alpha-synthesize my-config.json --stop-after discovery
```

Copy the printed output directory into `RUN`, then edit the Stage 2 settings
in `my-config.json` and run

```bash
RUN="experiments/synthesis/<timestamp>"
z3alpha-synthesize my-config.json \
    --from-library "$RUN/discovery/library.jsonl" \
    --output revised-strategy.txt
```

The logic, timeout, relative training file paths and file contents must match
the original run. You can change portfolio construction and Stage 2 settings.

Z3-alpha also automatically reuses individual solver measurements across
runs when the benchmark, strategy and execution settings match. This can
shorten subsequent runs.
