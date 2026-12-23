# Z3-alpha2 slides

This deck comes from the [PhD thesis repository at `3395dcb`](https://github.com/JohnLyu2/phd-thesis/tree/3395dcb/slides/z3alpha2).
The MCTS figures retain their source contents and paths. The local deck replaces
the original “Progress” page with a QF_NIA search-space comparison.

Build the PDF from the Z3alpha repository root with Typst 0.15.1.

```sh
typst compile --root . slides/z3alpha2/main.typ slides/z3alpha2/z3alpha2.pdf
```

The theme uses Helvetica Neue or Arial for text, with Liberation Sans as a
fallback on Linux, and New Computer Modern Math for equations. The deck has
19 main slides, a backup divider, and 3 backup slides.

The training coverage figure uses the first 96 distinct strategies in discovery
order, including placement trials. QF_BV uses the hybrid arm of diversity-96.
QF_NIA and QF_LIA use standard Terra from exclusion-200. Each comparison uses
the corresponding layered UCT control and 256 training instances. To regenerate
the SVG on the experiment host, run `python3 slides/z3alpha2/training_coverage.py`
from the repository root.
