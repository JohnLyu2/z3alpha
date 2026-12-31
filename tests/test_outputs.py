from datetime import datetime, timezone
from unittest.mock import patch

from z3alpha.outputs import create_run_dir


def test_run_directories_are_unique_within_a_second(tmp_path):
    parent = tmp_path / "runs"
    with patch("z3alpha.outputs.datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 31, 10, 30, tzinfo=timezone.utc)
        runs = [create_run_dir(parent) for _ in range(3)]
        clock.now.assert_called_with(timezone.utc)

    assert [run.name for run in runs] == [
        "2026-12-31_10-30-00",
        "2026-12-31_10-30-00_001",
        "2026-12-31_10-30-00_002",
    ]
    assert sorted(parent.iterdir()) == runs
