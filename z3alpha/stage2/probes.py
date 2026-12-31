"""Extract the configured integer Z3 probes once in benchmark order."""

import numpy as np
from z3 import Goal, Probe, parse_smt2_file


def extract_probes(benchmarks, config):
    if not config.max_if_depth:
        return {}, {}
    probes = {name: Probe(name) for name in config.probes}
    values = {name: np.empty(len(benchmarks), dtype=np.int64) for name in probes}
    for i, path in enumerate(benchmarks):
        goal = Goal()
        goal.add(parse_smt2_file(path))
        for name, probe in probes.items():
            values[name][i] = int(probe(goal))

    thresholds = {}
    for name, column in values.items():
        ordered = np.sort(column)
        thresholds[name] = {
            p: int(ordered[int(len(column) * (p / 100))]) for p in config.percentiles
        }
    return values, thresholds
