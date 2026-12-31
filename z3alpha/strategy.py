"""Immutable linear strategies, independent of the search grammar and Z3 build."""

from dataclasses import dataclass
import re


def _atom(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[^\s():;\x00]+", value):
        raise ValueError(f"Invalid tactic atom: {value!r}")
    return value


def _value(value) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


@dataclass(frozen=True)
class Tactic:
    name: str
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        _atom(self.name)
        items = tuple(sorted((_atom(k), _atom(v)) for k, v in self.parameters))
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate parameter")
        object.__setattr__(self, "parameters", items)

    @classmethod
    def configured(cls, name, params, grid):
        return cls(name, tuple(
            (key, _value(value)) for key, value in (params or {}).items()
            if key not in grid or _value(value) != _value(grid[key]["default"])
        ))

    def __str__(self):
        if not self.parameters:
            return self.name
        args = " ".join(f":{key} {value}" for key, value in self.parameters)
        return f"(using-params {self.name} {args})"


@dataclass(frozen=True)
class LinearStrategy:
    tactics: tuple[Tactic, ...]

    def __post_init__(self):
        if not isinstance(self.tactics, tuple) or not self.tactics or not all(
            isinstance(tactic, Tactic) for tactic in self.tactics
        ):
            raise ValueError("Expected a nonempty tuple of tactics")

    def __str__(self):
        body = " ".join(map(str, self.tactics))
        return body if len(self.tactics) == 1 else f"(then {body})"

    def to_json(self):
        return [{"name": t.name, "parameters": dict(t.parameters)} for t in self.tactics]

    @classmethod
    def from_json(cls, data):
        if not isinstance(data, list) or any(
            not isinstance(t, dict) or set(t) != {"name", "parameters"}
            or not isinstance(t["parameters"], dict) for t in data
        ):
            raise ValueError("Invalid linear strategy")
        return cls(tuple(Tactic(t["name"], tuple(t["parameters"].items())) for t in data))
