"""Portable, ordered stage-one measurements. No executable object serialization."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

from z3alpha.evaluation.performance import PerformanceMatrix
from z3alpha.strategy import LinearStrategy
from z3alpha.evaluation.cache import file_digest
from z3alpha.utils import create_benchmark_list

Result = tuple[bool, float, str]


def benchmark_manifest(paths, train_dir):
    root = Path(train_dir).absolute()
    return [{"path": Path(p).absolute().relative_to(root).as_posix(), "sha256": file_digest(p)}
            for p in paths]


@dataclass(frozen=True)
class StrategyLibrary:
    logic: str
    timeout: int
    benchmarks: list[str]
    results: dict[LinearStrategy, list[Result]]  # insertion order is discovery order
    provenance: dict

    def __post_init__(self):
        if not self.benchmarks or not self.results:
            raise ValueError("A library requires benchmarks and evaluated strategies")
        for strategy, rows in self.results.items():
            if not isinstance(strategy, LinearStrategy) or len(rows) != len(self.benchmarks):
                raise ValueError("Invalid strategy or incomplete measurement matrix")
            for solved, seconds, status in rows:
                if (type(solved) is not bool or not isinstance(status, str)
                        or solved != (status in ("sat", "unsat"))
                        or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0):
                    raise ValueError(f"Invalid measurement for {strategy}")

    def performance_matrix(self) -> PerformanceMatrix:
        return PerformanceMatrix.from_results(self.results, self.benchmarks, self.timeout)

    def save(self, path: Path, train_dir: str):
        header = dict(version=2, logic=self.logic, timeout=self.timeout,
                      benchmarks=benchmark_manifest(self.benchmarks, train_dir),
                      strategies=len(self.results), provenance=self.provenance)
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as out:
            print(json.dumps(header, allow_nan=False), file=out)
            for strategy, rows in self.results.items():
                print(json.dumps([strategy.to_json(), rows], allow_nan=False), file=out)
        temp.replace(path)

    @classmethod
    def load(cls, path: Path, *, logic: str, timeout: int, train_dir: str):
        with path.open(encoding="utf-8") as source:
            header = json.loads(source.readline())
            if header.get("version") != 2:
                raise ValueError("Unsupported strategy library version")
            if (header["logic"], header["timeout"]) != (logic, timeout):
                raise ValueError("Strategy library logic or timeout mismatch")
            paths = create_benchmark_list([train_dir])
            if header["benchmarks"] != benchmark_manifest(paths, train_dir):
                raise ValueError("Strategy library benchmark paths or contents changed")
            results = {}
            for line in source:
                data, rows = json.loads(line)
                strategy = LinearStrategy.from_json(data)
                if strategy in results:
                    raise ValueError("Duplicate strategy in library")
                results[strategy] = [tuple(row) for row in rows]
            if len(results) != header["strategies"]:
                raise ValueError("Incomplete strategy library")
        return cls(logic, timeout, paths, results, header["provenance"])
