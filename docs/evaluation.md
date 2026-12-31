# Evaluating Synthesized Strategies

Compare a [synthesized strategy](synthesis.md) against default Z3 on a
separate test set to see how well it performs on new problems.

## 1. Running evaluation

If you saved your strategy to `strategy.txt`, create `evaluation.json` in the
repository root with the following configuration.

```json
{
  "solvers": {
    "z3": {},
    "z3alpha": {"strategy_file": "strategy.txt"}
  },
  "eval_dir": "benchmarks/test",
  "timeout": 10,
  "res_dir": "experiments/evaluation"
}
```

Set `eval_dir` to the directory containing your test problems and `timeout`
to the time limit in seconds for each solver on each problem.

Run the evaluation from the repository root.

```bash
python scripts/eval_solvers.py evaluation.json
```

Both configurations run on the same test problems.

## 2. Understanding the results

Each evaluation creates a directory named after its UTC start time.

```text
experiments/evaluation/2026-12-31_10-30-00/
├── summary.csv
├── measurements.csv
└── config.json
```

Open **`summary.csv`** to compare overall performance.

| Metric | Description | Better |
| --- | --- | --- |
| Solved | Number of problems solved within the timeout | Higher |
| PAR-2 | Mean runtime, counting each unsolved problem as twice the timeout | Lower |
| PAR-10 | Mean runtime, counting each unsolved problem as ten times the timeout | Lower |

For example, with a 10-second timeout, an unsolved problem counts as
20 seconds for PAR-2 and 100 seconds for PAR-10.

For individual problem results, see `measurements.csv`. The `config.json`
file records the evaluation configuration and machine settings.
