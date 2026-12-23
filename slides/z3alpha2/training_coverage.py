"""Rebuild the training coverage chart from the frozen pilot discovery orders."""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "experiments/flat-five-96-416"
FAMILIES = {
    "QF_BV": "Sage2", "QF_NIA": "MathProblems",
    "QF_LIA": "nec-smt",
}


def coverage(folder, labels):
    order = json.loads((folder / "frozen.json").read_text())["strategies"][:96]
    trials = {s: {} for s in order}
    assert len(trials) == len(order)
    with (folder / "linear_strategy_per_benchmark.csv").open() as stream:
        for row in csv.DictReader(stream):
            s, path = row["strat"], row["benchmark"]
            if s in trials:
                assert path in labels and path not in trials[s]
                assert (row["solved"] == "True") == (row["status"] in ("sat", "unsat"))
                trials[s][path] = row["status"]
    solved, curve = set(), [0]
    for rows in trials.values():
        assert rows.keys() == labels.keys()
        hits = {p for p, status in rows.items() if status in ("sat", "unsat")}
        # A conflicting strategy consumes budget but contributes no solves.
        if all(labels[p] in (None, rows[p]) for p in hits):
            solved.update(hits)
        curve.append(len(solved))
    return curve


def collect():
    for logic, family in FAMILIES.items():
        labels = {}
        for path in (ROOT / family / "train.txt").read_text().splitlines():
            with open(path) as stream:
                match = re.search(r"\(set-info\s+:status\s+(sat|unsat)\s*\)", stream.read(65536))
            labels[path] = match[1] if match else None
        assert len(labels) == 256
        # Same variants as the test table.
        batch, variant = ("diversity-96", "hybrid") if logic == "QF_BV" else ("exclusion-200", "terra-c1.0")
        curves = [coverage(ROOT / batch / family / arm, labels) for arm in ("layered-uct", variant)]
        assert [len(c) - 1 for c in curves] == [96, 96]
        yield logic, curves


def chart():
    ink, muted = "#202A32", "#52646B"
    colors = ("#B95719", "#00756F")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="455" viewBox="0 0 1260 455">',
           f'<g font-family="Liberation Sans" fill="{ink}">']

    def label(x, y, text, size=18, weight=400, anchor="middle", color=ink):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{weight}" fill="{color}">{text}</text>')

    def baseline(x, y, width):
        svg.append(f'<path d="M{x} {y:.2f}h{width}" stroke="{muted}" '
                   'stroke-width="2.8" stroke-dasharray="9 6"/>')

    baseline(323, 27, 43)
    label(377, 35, "Z3 (default)", 23, 700, "start")
    for i, method in enumerate(("Z3-alpha", "Z3-alpha2")):
        x = 553 + 206 * i
        svg.append(f'<path d="M{x} 27h43" stroke="{colors[i]}" stroke-width="4"/>')
        label(x + 54, 35, method, 23, 700, "start")
    svg.append('<text transform="translate(23 229) rotate(-90)" text-anchor="middle" '
               'font-size="23">Training instances solved (%)</text>')
    for i, (logic, curves) in enumerate(collect()):
        left, width, bottom = 88 + i * 399, 343, 355
        label(left + width / 2, 83, logic, 26, 700)
        for tick in (0, 25, 50, 75, 100):
            y = bottom - tick * 2.4
            svg.append(f'<path d="M{left} {y}h{width}" stroke="#D1DBDA" stroke-width="1.3"/>')
            label(left - 10, y + 6, tick, 18, 400, "end", muted)
        for tick in (0, 24, 48, 72, 96):
            label(left + tick * width / 96, bottom + 29, tick, 19, color=muted)
        default = json.loads((ROOT / FAMILIES[logic] / "default.json").read_text())["train"]
        assert default["total"] == 256
        baseline(left, bottom - 240 * default["solved"] / default["total"], width)
        for color, curve in zip(colors, curves):
            path = f"M{left} {bottom}"
            for n, count in enumerate(curve[1:], 1):
                x, y = left + n * width / 96, bottom - count * 240 / 256
                path += f"H{x:.2f}V{y:.2f}"
            svg.append(f'<path d="{path}" stroke="{color}" stroke-width="3.7" fill="none"/>')
            svg.append(f'<circle cx="{x}" cy="{y}" r="4.6" fill="{color}"/>')
        print(logic, [curve[-1] for curve in curves])
    label(656, 435, "Number of distinct strategies evaluated", 23)
    svg.append("</g></svg>")
    (HERE / "figures/training-coverage.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    chart()
