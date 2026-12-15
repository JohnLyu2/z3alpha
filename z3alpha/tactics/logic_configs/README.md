# Logic configs

One JSON file per SMT-LIB logic (e.g. `QF_NIA.json`), loaded by
[`z3alpha.tactics.logic_config.load_logic_config`](../logic_config.py). Each
file defines the tactic action space (and optional parameter search grid)
that stage-1 MCTS is allowed to pick from for that logic.

`default.json` is not an automatic fallback — it's only used if a caller
explicitly requests `logic="default"`.

Tactic names, param names, and `"default"` values below are validated
against **z3 4.16.0**. If the project's z3 version changes, re-run the
validator (see below) — defaults and accepted params can change between
versions.

## Z3-alpha study profiles

The five stock QF profiles contain the union of tactics reachable from each
starting logic in study revision `e753a54` (`alphasmt/strat_tree.py`),
with the candidate values for that starting logic from `alphasmt/params.py`.
Each tactic is available directly. For example, QF_NIA includes the QF_BV
and SAT actions previously reached via `nla2bv` and bit-blasting. The flat
menu permits additional orderings, including `bit-blast` without a preceding
`simplify`. The QF_LIA study grammar disabled the `pb2bv` conversion.

| Starting logic | Tactics | Tunable tactic parameters |
| --- | ---: | ---: |
| QF_BV | 14 | 10 |
| QF_LIA | 11 | 13 |
| QF_LRA | 7 | 6 |
| QF_NIA | 20 | 15 |
| QF_NRA | 17 | 15 |
| QF_S | 12 | 4 |

The QF_S study used a custom Z3str4 build for its string tactics. Its
[synthesis configuration](../../../data/ijcai24/configs/synthesis/qfs.json)
loads the [Z3str4 profile](../../../data/ijcai24/configs/z3str4/QF_S.json).
Use the study's solver build for this profile. Parameter counts count each
tactic–parameter pair once. Candidate values follow the study even when
they omit the solver default, as for `nla2bv_max_bv_size`.

## Format

Top-level keys are Z3 tactic names. Linear search uses these names directly as actions. Each entry is:

```json
"simplify": {
  "solver": false,
  "params": {
    "elim_and": { "default": "false", "values": ["true", "false"] }
  }
}
```

- `"solver"` (optional, default `false`): `true` if this tactic terminates a
  strategy (goes in `solver_tactics`); `false` if it's a preprocessing step
  that hands off to another tactic (goes in `preprocess_tactics`).
- `"params"` (optional, default `{}`): a search grid for `using-params`.
  Each param maps to `{"default": ..., "values": [...]}`, where `"default"`
  is z3's own default for that param (used as a baseline/no-op choice) and
  `"values"` is the grid of values to try instead. Bool-valued params use
  the strings `"true"`/`"false"` (not JSON booleans), since they're rendered
  verbatim into the `(using-params ...)` tactic string.

A tactic with no params at all (e.g. `"ctx-simplify": {}`) is just applied
by name, with no `using-params` wrapper.

The `"params"` grids are consumed by the UCB1 MAB parameter search during
stage-1 MCTS (see [`z3alpha/mcts/param_selection.py`](../../mcts/param_selection.py)).

## Keeping this in sync with z3

[`scripts/validate_logic_configs.py`](../../../scripts/validate_logic_configs.py)
checks every tactic name, param name, and declared `"default"` against the
z3 binary itself:

```sh
python scripts/validate_logic_configs.py            # check
python scripts/validate_logic_configs.py --config-dir path/to/logic-configs
python scripts/validate_logic_configs.py --fix       # auto-correct defaults
```

Run this after bumping the z3 version, or after editing any of these files.
