"""Persistent per-instance solver measurements shared by evaluation and search."""
import hashlib
import json
import os
import shutil
import socket
import sqlite3
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=32768)
def _digest(path, signature):
    # The stat signature invalidates the in-process hash memo when a file changes.
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_digest(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _digest(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns, stat.st_mtime_ns))


def benchmark_key(path):
    # Solver wrappers may use the input filename as well as its contents.
    return json.dumps([os.path.abspath(path), file_digest(path)])


def measurement_key_prefix(executable, args, timeout, workers, strategy):
    binary = shutil.which(executable)
    if binary is None:
        raise FileNotFoundError(f"Solver executable not found: {executable}")
    settings = [socket.gethostname(), os.path.abspath(binary), file_digest(binary), args, float(timeout), workers, None if strategy is None else str(strategy)]
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


class MeasurementCache:
    def __init__(self, path):
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS measurements_v1 "
            "(settings TEXT, benchmark TEXT, status TEXT, runtime REAL, "
            "PRIMARY KEY (settings, benchmark)) WITHOUT ROWID"
        )

    def get(self, settings, benchmark):
        return self.db.execute(
            "SELECT status, runtime FROM measurements_v1 WHERE settings=? AND benchmark=?",
            (settings, benchmark),
        ).fetchone()

    def record(self, settings, benchmark, status, runtime):
        # Keep the first completed measurement when concurrent runs overlap.
        if status in {"sat", "unsat", "unknown", "timeout"}:
            self.db.execute(
                "INSERT OR IGNORE INTO measurements_v1 VALUES (?, ?, ?, ?)",
                (settings, benchmark, status, runtime),
            )
            return self.get(settings, benchmark)
        return status, runtime

    def close(self):
        self.db.close()


def open_measurement_cache():
    location = os.environ.get("Z3ALPHA_RESULT_CACHE")
    if location == "off":
        return None
    if location is None:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        location = base / "z3alpha" / "measurements.sqlite3"
    return MeasurementCache(location)
