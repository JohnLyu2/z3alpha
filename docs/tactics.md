# Configuring Tactics and Parameters

Z3-alpha provides a predefined search space for each supported SMT logic.
You can customize the available tactics and parameter values to better suit
your problems.

See [Strategy synthesis](synthesis.md) for instructions on synthesizing
strategies using these configurations.

## 1. Built-in search spaces

The [built-in configurations](../z3alpha/tactics/logic_configs/) are stored
as JSON files, one per logic. Z3-alpha selects the file based on the
`logic` field in your synthesis configuration.

| Logic | Tactics | Tunable parameters |
| --- | ---: | ---: |
| [QF_BV](../z3alpha/tactics/logic_configs/QF_BV.json) | 14 | 10 |
| [QF_LIA](../z3alpha/tactics/logic_configs/QF_LIA.json) | 11 | 13 |
| [QF_LRA](../z3alpha/tactics/logic_configs/QF_LRA.json) | 7 | 6 |
| [QF_NIA](../z3alpha/tactics/logic_configs/QF_NIA.json) | 20 | 15 |
| [QF_NRA](../z3alpha/tactics/logic_configs/QF_NRA.json) | 17 | 15 |
| [SAT](../z3alpha/tactics/logic_configs/SAT.json) | 7 | 5 |

## 2. Customizing the search space

From the repository root, copy an existing configuration into your own directory.

```bash
mkdir my-tactics
cp z3alpha/tactics/logic_configs/QF_NIA.json my-tactics/
```

Edit `my-tactics/QF_NIA.json` to add or remove tactics, choose which parameters
to tune or change their candidate values.

Set `logic_config_dir` in your synthesis configuration to the directory
containing your custom file. Save the following example as `my-config.json`
and adjust `train_dir` to point to your training problems.

```json
{
  "logic": "QF_NIA",
  "logic_config_dir": "my-tactics",
  "train_dir": "benchmarks/train",
  "timeout": 10,
  "stage1": {"simulations": 200},
  "stage2": {"simulations": 10000}
}
```

Run synthesis as usual.

```bash
z3alpha-synthesize my-config.json --output strategy.txt
```

Z3-alpha uses `my-tactics/QF_NIA.json` for this run. If the directory has no
file for the requested logic, Z3-alpha uses the corresponding built-in file.
Check `tactics.json` in the run directory to see the configuration used.

## 3. Configuration format

Each entry defines a Z3 tactic and its optional tunable parameters. This
example defines two preprocessing tactics and one solver tactic.

```json
{
  "simplify": {
    "params": {
      "elim_and": {
        "default": "false",
        "values": ["true", "false"]
      }
    }
  },
  "solve-eqs": {},
  "smt": {
    "solver": true,
    "params": {
      "random_seed": {
        "default": 0,
        "values": [0, 100, 200]
      }
    }
  }
}
```

### Tactics

| Field | Default | Description |
| --- | --- | --- |
| `solver` | `false` | Whether the tactic terminates a linear strategy |
| `params` | `{}` | Parameters and candidate values available for tuning |

**Preprocessing tactics** such as `simplify` and `solve-eqs` transform the
problem before another tactic is applied. **Solver tactics** such as `smt`
end a linear strategy. Include at least one solver tactic in each configuration.

### Parameters

| Field | Description |
| --- | --- |
| `default` | The parameter's default value in Z3 |
| `values` | Candidate values that Z3-alpha can explore |

Use the strings `"true"` and `"false"` for Boolean parameters and numbers
for integer parameters.

For example, the configuration above allows Z3-alpha to discover strategies
such as

```lisp
(then simplify solve-eqs smt)
```

or

```lisp
(then (using-params simplify :elim_and true)
      (using-params smt :random_seed 100))
```

## 4. Validating your configuration

After editing a configuration or switching Z3 versions, check that the
tactic names, parameter names and declared defaults match your installed Z3.

```bash
python scripts/validate_logic_configs.py --config-dir my-tactics
```

To validate all built-in configurations, run

```bash
python scripts/validate_logic_configs.py
```
