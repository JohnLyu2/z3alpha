# Synthesizing Z3 strategies

Start with the [quick start configuration](../examples/quickstart/synthesis.json).
Run commands from the repository root after [setup](../README.md#installation).

```bash
cfg=examples/quickstart/synthesis.json
z3alpha-synthesize "$cfg" --output strategy.txt
```

To train on your own benchmarks, copy the configuration and change `logic`,
`train_dir` and `timeout`. Reserve the test instances for
[evaluation](evaluation.md).

## How Z3-alpha works

1. **Discover linear strategies.** Layered Monte Carlo tree search uses UCT to
   choose tactics and separate bandits to tune their parameters. Z3 evaluates
   each completed strategy on the training instances.
2. **Select a portfolio.** Greedy selection starts with the best single strategy
   and adds strategies that improve the portfolio on the training set.
3. **Synthesize a branched strategy.** Stage two searches for conditions and
   time limits that combine the selected strategies. It scores candidates
   using benchmark probes and the measurements from stage one.

## Machine settings

The example uses Z3 4.16.0, matching the supplied [machine settings](../env_config.json).
If you use another installation, update the following fields as needed.

- `z3_path` — path to the Z3 binary (default: `z3` on `PATH`)
- `z3_version` — if set, the binary version is verified at startup
- `workers` — parallel benchmark evaluations per simulation (default: 4)
- `machine_name` — informational label for result logs

Omitted fields use their default values.

## Training inputs

| Field | Meaning |
| --- | --- |
| `logic` | SMT-LIB logic used to load the tactic and parameter configuration |
| `train_dir` | Directory containing the training instances. All `.smt2` files under it are loaded recursively. |
| `timeout` | Positive integer time limit in seconds per instance. Stage two uses this budget when simulating strategies from saved measurements. |
| `value_type` | Search reward for both stages. Defaults to `par10`. Also accepts `par2` and `#solved`. |

Optional fields include `z3path`, `logic_config_dir`, `parent_log_dir` and
`log_level`. Set the worker count in `env_config.json` using `workers`.

## Search and portfolio settings

The [IJCAI configurations](../artifacts/ijcai24/configs/synthesis/) and the
[quick start example](../examples/quickstart/synthesis.json) use the same three sections.

| Field | Meaning |
| --- | --- |
| `stage1.simulations` | Simulations for linear strategy discovery |
| `portfolio.max_size` | Maximum number of selected strategies. Omit for no cap. |
| `stage2.simulations` | Simulations for branched strategy synthesis |

**Stage one** uses layered UCT to discover linear strategies. A simulation can
revisit a previously evaluated strategy. The strategy library stores each
distinct strategy once, in discovery order. Version 2 stores each strategy as
an ordered JSON array of tactics with a name and a parameter map. Text files
and CSV reports still use Z3 syntax. Replay requires a version 2 library.

**Portfolio selection** greedily adds the strategy with the largest improvement
over the current portfolio. Set `portfolio.objective` to `solved` (default) or
`par10`. After the first selection, each addition must have a positive gain
at least as large as `portfolio.min_improvement` (default 0). The threshold is
measured in additional solved instances or seconds saved in mean PAR-10.
Ties follow discovery order.

**Stage two** defaults to `branched-mcts`. It combines the selected strategies
using probes and time limits. The other values of `stage2.algorithm` are
`single` for the first selected strategy and `ml-selector` for a learned
per-instance selector. These two options do not require a simulation count.

Each MCTS stage has its own `c_uct` (default 0.5) and `random_seed` (default 0).
The ML selector uses the stage-two seed. The following command overrides
only the stage-one settings.

```bash
z3alpha-synthesize "$cfg" --c-uct 0.6 --random-seed 42
```

During tree traversal, stage one learns parameter values separately for each
tactic path. Random rollouts use Z3 defaults. Both the tactic tree and parameter
bandits retain the best observed reward. For the same seed and evaluation
results, reordering tactics or parameter values leaves tie-breaking and rollouts
unchanged. See the [tactic configuration guide](tactics.md)
to change the available actions.

## Outputs

Use `--output FILE` with `branched-mcts` or `single` to save an extra copy
of the final strategy. Parent directories are created as needed. A successful
run replaces any existing file at that path. The option also works with
`--from-library`. Omit it for `--stop-after` and `ml-selector`.

The default run writes these files to `experiments/synthesis/out-<timestamp>/`.

- `strategy_library.jsonl` — all discovered strategies and their measurements
- `portfolio.json` — selected strategies, marginal gains and selection settings
- `stage2.json` — the final method and its configuration
- `linear_strategy_summary.csv` — per-strategy: simulation id, strategy string, `n_solved`, `par2_avg`, `par10_avg`
- `linear_strategy_per_benchmark.csv` — per-instance outcomes (`sat`/`unsat`/`unknown`/`timeout`/`error`, solve time)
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
cfg=examples/quickstart/synthesis.json
z3alpha-synthesize "$cfg" --stop-after discovery
```

Replace `<timestamp>` with the value in the printed output path.
Each invocation below creates a new output directory and reuses the same
measurements. The training files are still needed for probes and features.
To replay on another machine, change `train_dir` to the copied directory.
The relative paths, file contents, logic and timeout must match.

```bash
library="experiments/synthesis/out-<timestamp>/strategy_library.jsonl"
z3alpha-synthesize "$cfg" --from-library "$library" --stop-after portfolio
z3alpha-synthesize "$cfg" --from-library "$library" --stage2 single
z3alpha-synthesize "$cfg" --from-library "$library" --stage2 branched-mcts
z3alpha-synthesize "$cfg" --from-library "$library" --stage2 ml-selector
```

Single and branched synthesis write `synthesized_strategy.txt`. ML selection
writes `selector.pkl`. Each replay builds a fresh portfolio from the saved
library using the current portfolio settings.

## Measurement cache

Search and evaluation share per-instance solver measurements in
`$XDG_CACHE_HOME/z3alpha/measurements.sqlite3` (by default under `~/.cache`).
Matching rows reuse the original status and wall time. The key includes the host,
solver path and executable digest, arguments, timeout, worker count, strategy
text, and benchmark path and content digest. Each search still counts every
distinct strategy it discovers. Set `Z3ALPHA_RESULT_CACHE` to a database path
to isolate a comparison, or to `off` to collect fresh timings. Use a separate
database if external solver dependencies or machine conditions change.

## Branched search grammar

The following optional fields in `stage2` control `branched-mcts`.

| Field | Default | Meaning |
| --- | --- | --- |
| `max_if_depth` | 3 | Maximum nested probe decisions. Zero disables probes. |
| `timeouts` | [2, 8, 32, 128, 512] | Positive integer seconds available for an attempt. An empty list disables schedules. |
| `probes` | ["num-consts", "num-exprs", "size"] | Subset of these Z3 probes to evaluate on the original training goals. |
| `percentiles` | [90, 70, 50] | Integer percentiles from 1 to 99 for branching thresholds. |

Branched search follows prefixes of the selected linear strategies. The cached
evaluator scores the whole training set using each strategy's standalone
measurements. As in the original simulator, a retry charges the shared prefix
again. Nested fallbacks inherit the enclosing time limit. These estimates can
differ from executing the combined strategy in Z3. Evaluate the final strategy
with the solver to measure its actual performance.
