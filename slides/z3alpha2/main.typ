// Extracted from slides/comp-exam/main.tex, frames 14–18 and 21–29.
// The wording, sequence, figures' content, and numerical results follow that source.
#import "theme.typ": *
#show: theme

// Source: exam frame 21 (Z3-alpha2 section cover).
#block[
  #set par(spacing: 0pt)
  #text(size: 64pt, weight: "bold")[Z3-alpha2]
  #v(14pt)
  #text(size: 33pt)[LLM-Guided Monte Carlo Tree Search#linebreak()for SMT Strategy Synthesis]
  #v(28pt)
  #line(length: 64pt, stroke: 3pt + blue)
]

#include "mcts.typ"

// Source: exam frame 22.
#slide[Limitations of Z3-alpha][
  - #text(fill: blue)[*The search starts from scratch.*] MCTS learns all of its search knowledge from expensive solver evaluations, missing opportunities to leverage known domain knowledge.

    #small[#text(fill: muted)[For example, a solver developer may know that applying `bit-blast` before `simplify` needlessly inflates the resulting SAT encoding—MCTS has to buy that lesson with evaluations.]]

  - #text(fill: blue)[*Lessons stay in one subtree.*] A tactic interaction learned under one prefix may have to be rediscovered under another.

    #small[#text(fill: muted)[For example, the same `bit-blast` before `simplify` lesson, learned in one subtree, does not automatically transfer to the same pair elsewhere in the tree, and the lesson has to be learnt again.]]

  #v(12pt)
  #box(color: blue)[#small[As the tactic and parameter space grows, starting from scratch and relearning across branches become more costly under a fixed solver-evaluation budget.]]
]

// Source: exam frame 23; Silver et al., Nature 2016; Silver et al., Science 2018.
#slide[PUCT: Guiding Selection with a Prior][
  #small[Go has an *enormous search space* ($approx 250^150$ move sequences). Under traditional UCT, any under-visited action is explored, wasting budget on hopeless moves.]
  #v(10pt)
  #small[*AlphaGo* #note[\[Silver+, _Nature_’16\]] and *AlphaZero* #note[\[Silver+, _Science_’18\]] instead use *PUCT*, where a *policy network* trained by human games/self-play scores the moves before MCTS, supplying a #text(fill: orange.darken(15%))[*prior* $P(s,a)$]:]
  #v(8pt)
  $ arg max_a quad Q(s,a) + c thin #text(fill: orange.darken(15%))[$bold(P(s,a))$] frac(sqrt(N_("parent")), 1 + N(s,a)) $
  #align(center)[#note[$Q(s,a)$: action value · $N(s,a)$: visit count · $N_("parent")$: visits to $s$ · $c$: exploration constant]]
  #v(12pt)
  #box(color: green)[#small[
    - The prior scales exploration, narrowing the effective branching factor.
    - As $N$ grows, $Q$ takes over: the prior guides early, evidence decides later.
  ]]
]

// Source: exam frame 24. Prompt and probabilities are the illustrative exam example.
#slide[Z3-alpha2 Uses LLM-Derived Priors for PUCT][
  Z3-alpha2 replaces Z3-alpha’s UCT tree policy with *PUCT*, where the prior comes from an *LLM* rather than a policy network:
  #v(12pt)
  $ arg max_a quad Q(s,a) + c thin underbrace(#text(fill: orange.darken(15%))[$bold(P(s,a))$], "from the LLM") frac(sqrt(N_("parent")), 1 + N(s,a)) $
  #v(14pt)
  #grid(columns: (1.35fr, 36pt, 1fr), align: horizon,
    box(color: muted)[#text(size: 16pt)[
      *prompt* (abridged)
      #v(8pt)
      ```text
      Logic: QF_BV.
      Strategy so far:
      (then simplify solve-eqs <S>)
      Candidates: bit-blast, aig, smt, ...

      Score 0-5 how promising each
      candidate is as the next tactic here.
      ```
    ]],
    align(center)[#text(fill: orange)[→]],
    box(color: orange)[#text(size: 20pt)[
      *LLM → $P(s,a)$* #note[(after softmax)]
      #v(14pt)
      #table(columns: (1fr, auto), stroke: none, inset: 5pt,
        [`bit-blast`], [0.42], [`smt`], [0.23], [`aig`], [0.13], […], [],
      )
    ]],
  )
]

// Source: exam frame 25. Repeated title intentionally preserved.
#slide[Z3-alpha2 Uses LLM-Derived Priors for PUCT][
  #v(22pt)
  - Z3-alpha2 draws the prior from an LLM, rather than from a policy network trained for the task as in AlphaGo/AlphaZero.
  - It leverages the LLM’s own domain knowledge, and further references—such as the strategy documentation and relevant solver source code—can be provided in context.
  - It can also keep a memory of the lessons from its successes and failures, which later rankings draw on.
]

// Source: exam frame 26; all empirical counts reproduced from its callout.
#slide[A Persistent, Grounded Strategy Knowledge Memory][
  #v(4pt)
  #grid(columns: (1fr, 100pt, 1.2fr, 32pt, 1fr), align: horizon,
    box[*Search & Eval Loop*],
    align(center)[#text(size: 16pt, fill: blue)[results →] #linebreak() #text(size: 16pt, fill: green)[← examples\ & lessons]],
    box(color: green)[#text(size: 21pt)[*Knowledge Memory*\ performance dataset\ distilled lessons]],
    align(center)[#text(fill: orange)[←]],
    box(color: orange)[#text(size: 20pt)[*Grounding*\ docs & materials\ source code\ controlled experiments]],
  )
  #v(28pt)
  #box(color: green)[#text(size: 21pt)[
    #text(fill: green)[*Example of a distilled lesson*]
    #v(10pt)
    On hard SMT-LIB QF_BV instances (Z3 cannot solve within 5 s) the `sls` tactic solves only 788/4525 (17%) on its own: it cannot prove UNSAT, and these instances are mostly UNSAT. But it reaches satisfiable ones that no CDCL-based strategy finds, adding 69 instances the rest of the portfolio misses. Keep it as a portfolio arm, never as the single strategy.
  ]]
]

#slide[Expanding the Tactic & Parameter Space][
  #set text(size: 21pt)
  With a fixed evaluation budget, larger search spaces challenge Z3-alpha because
  it relies solely on solver evaluations and learns only within each branch.

  Earlier Z3-alpha and FastSMT experiments used hand-picked subsets of tactics
  and parameters, which can leave effective strategies out of reach.
  #v(12pt)
  #set text(size: 20pt)
  #table(columns: (1fr, 1fr, 1fr, 1.2fr, 1.2fr),
    align: (left, center, center, center, center), stroke: none,
    inset: (x: 10pt, y: 7pt),
    table.hline(stroke: 0.8pt + blue),
    table.cell(rowspan: 2, align: left + horizon)[*Logic*],
    table.cell(colspan: 2)[*Tactics*],
    table.cell(colspan: 2)[*Tactic–parameter pairs*],
    table.hline(start: 1, stroke: 0.5pt + rgb("#DCE2E2")),
    [Original], [#text(fill: blue)[*Expanded*]],
    [Original], [#text(fill: blue)[*Expanded*]],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [QF_BV],  [14], [*22*], [10], [*275*],
    [QF_NIA], [20], [*40*], [15], [*631*],
    [QF_NRA], [17], [*39*], [15], [*588*],
    [QF_LIA], [11], [*38*], [13], [*608*],
    [QF_LRA], [7],  [*38*], [6],  [*590*],
    table.hline(stroke: 0.8pt + blue),
  )
]

#slide[Experimental Setup][
  #set text(size: 21pt)
  #small[#text(weight: "bold", fill: blue)[Benchmark selection.] For each logic, we select the family with the lowest baseline Z3 solve rate in the SMT-COMP 2026 24-second ranking among families with at least 100 competition instances.]
  #v(6pt)
  #table(columns: (1fr, 1.8fr, 0.85fr, 0.85fr),
    align: (left, left, right, right), stroke: none,
    inset: (x: 14pt, y: 6pt),
    table.hline(stroke: 0.8pt + blue),
    [*Logic*], [*Benchmark family*], [*Training*], [*Testing*],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [QF_BV], [Sage2], [256], [606],
    [QF_NIA], [MathProblems], [256], [844],
    [QF_NRA], [LassoRanker], [256], [565],
    [QF_LIA], [nec-smt], [256], [133],
    [QF_LRA], [LassoRanker], [256], [163],
    table.hline(stroke: 0.8pt + blue),
  )
  #v(12pt)
  #text(weight: "bold", fill: blue)[Search settings]
  #set list(spacing: 7pt)
  - Solver: Z3 4.16.0.
  - Timeout: 10 seconds per benchmark instance.
  - Search budget: 96 distinct strategies.
]

// Expanded exclusion menus, 96 distinct strategies. Z3-alpha and Z3-alpha2
// scores include selector overhead. QF_BV uses diversity-96, others exclusion-200.
#slide[Experimental Results][
  #set text(size: 22pt)
  #text(weight: "bold", fill: blue)[Test instances solved (%)]
  #v(10pt)
  #table(columns: (1fr, 1fr, 1fr, 1fr),
    align: (left, center, center, center), stroke: none,
    inset: (x: 14pt, y: 10pt),
    table.hline(stroke: 0.8pt + blue),
    [*Logic*], [*Z3 (default)*], [*Z3-alpha*], [*Z3-alpha2*],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [QF_BV], [32.8], [56.4], [*59.7*],
    [QF_NIA], [10.5], [17.9], [*40.6*],
    [QF_NRA], [25.7], [65.5], [—],
    [QF_LIA], [52.6], [53.4], [*54.9*],
    [QF_LRA], [12.9], [—], [17.2],
    table.hline(stroke: 0.8pt + blue),
  )
  #v(14pt)
  #small[*Z3-alpha2* uses GPT-6.1 Terra.]
]

#slide[Strategy Discovery During Search][
  #image("figures/training-coverage.svg", width: 100%)
  #v(16pt)
  #align(center)[#small[Each curve shows the cumulative percentage of training instances solved across all strategies discovered during search.]]
]

#slide[Planned Experiments][
  #set text(size: 22pt)
  #set list(spacing: 15pt)
  #text(size: 24pt, weight: "bold", fill: blue)[Baseline comparisons]
  #v(8pt)
  - LLM-based evolutionary search (e.g., ShinkaEvolve, Eureka).
  - Learning-based strategy synthesis (FastSMT).
  - Other SMT solvers (e.g., cvc5).

  #v(28pt)
  #text(size: 24pt, weight: "bold", fill: blue)[Ablation and robustness studies]
  #v(8pt)
  - Assess the contributions of individual LLM-guided components.
  - Evaluate robustness across different LLMs and random seeds.
]

// Discussion points following the architecture presentation.
#slide[Suggestions & Extensions][
  #grid(columns: (1fr, 1fr), gutter: 44pt,
    [
      #text(size: 24pt, weight: "bold", fill: blue)[Performance evaluation]
      #v(12pt)
      #set text(size: 21pt)
      #set list(spacing: 14pt)
      - Compare with solvers beyond Z3, including the virtual best solver (VBS) at competition.
      - Analyze performance by instance hardness.
      - Analyze cases where performance deteriorates.
    ],
    [
      #text(size: 24pt, weight: "bold", fill: blue)[LLM models and training]
      #v(12pt)
      #set text(size: 21pt)
      #set list(spacing: 14pt)
      - Compare performance across proprietary and open-source LLMs.
      - Explore whether fine-tuning (e.g., PPO, DPO, RLSF) can replace or complement the current paradigm.
    ],
  )
  #v(18pt)
  #text(size: 24pt, weight: "bold", fill: blue)[Broader applications]
  #v(8pt)
  #text(size: 21pt)[
    - Use knowledge accumulated during search to guide LLMs in selecting strategies directly and improving solver code.
  ]
]

// Backup slide divider.
#pagebreak()
#align(left + horizon)[
  #text(size: 54pt, weight: "bold")[Backup Slides]
  #v(18pt)
  #line(length: 64pt, stroke: 3pt + blue)
]

// Source: exam frame 27; z3alpha2/tables/smtcomp2026_results.tex.
#slide[Z3-alpha2 (preliminary) at SMT-COMP 2026][
  #text(size: 20pt)[A preliminary realization, submitted as a derived solver upon Z3-4.16.0.]
  #v(10pt)
  #align(center)[#text(size: 20pt)[*Official SMT-COMP 2026 Single Query results*]\ #note[(1200 s wall-clock timeout, $approx 30$ GB memory)]]
  #v(8pt)
  #set text(size: 17pt)
  #set table(inset: (x: 8pt, y: 5pt), stroke: none)
  #table(columns: (3.4fr, 1fr, 1fr, 1.2fr, 0.7fr), align: (left, right, right, right, right),
    table.hline(stroke: 0.8pt + blue),
    [*Division*], [*Instances*], [*Z3*], [*Z3-alpha2*], [*$Delta$*],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [Arith], [1,255], [1,084], [*1,111*], [+27],
    [QF_Bitvec], [2,540], [2,083], [*2,131*], [+48],
    [QF_Datatypes], [544], [293], [*324*], [+31],
    [QF_LinearIntArith], [1,965], [1,633], [*1,680*], [+47],
    [QF_Equality+NonLinearArith], [631], [475], [*489*], [+14],
    [QF_NonLinearIntArith], [2,857], [2,192], [*2,408*], [+216],
    [QF_NonLinearRealArith], [1,020], [916], [*946*], [+30],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [*Overall*], [*10,812*], [*8,676*], [*9,089*], [*+413*],
    table.hline(stroke: 0.8pt + blue),
  )
  #v(8pt)
  #set list(spacing: 6pt)
  - More instances solved in *every division*; PAR-2 improved by *17.6%* overall.
  - *Winner (sequential performance)* in Arith, QF_NonLinearIntArith, and QF_NonLinearRealArith.
]

// Source: exam frame 28 and its cited related work.
#slide[Positioning: the Problem][
  #v(12pt)
  #set text(size: 20pt)
  #table(columns: (0.55fr, 1.2fr, 1.2fr, 1.45fr), stroke: none, inset: (x: 10pt, y: 14pt),
    table.hline(stroke: 0.8pt + blue),
    [], [*Algorithm selection*], [*Algorithm configuration*], [#text(fill: blue)[*Strategy synthesis*]],
    table.hline(stroke: 0.5pt + rgb("#DCE2E2")),
    [*Chooses*], [one solver per instance], [parameter values for one solver], [build a decision procedure by sequencing, parameterizing, and branching tactics],
    [*Space*], [finite, the size of the portfolio], [large, but flat and fixed-shape], [grammar-defined, compositional, of unbounded size],
    [*Work*], [SATzilla #note[\[Xu+, JAIR’08\]], MachSMT #note[\[Scott+, STTT’23\]], SMT-Select],
    [SMAC #note[\[Hutter+, LION’11\]], ParamILS #note[\[Hutter+, JAIR’09\]]],
    [FastSMT #note[\[Balunović+, NeurIPS’18\]], StratEVO #note[\[Gálvez Ramírez+, ICTAI’16\]], Z3-alpha2],
    table.hline(stroke: 0.8pt + blue),
  )
]

// Source: exam frame 29; wording and comparisons preserved from that slide.
#slide[Positioning: Synthesis Approach][
  #set text(size: 21pt)
  #set list(spacing: 14pt)
  - StratEVO — *genetic programming* over strategies. It must be seeded with starting strategies, and local mutation is easily trapped in local minima.
  - FastSMT — *imitation learning* of a next-tactic policy, then compiled into a *decision tree*. It produces complicated strategies, and performance is not consistent.
  - *LLM + evolutionary search* (e.g. AlphaEvolve #note[\[Novikov+, ’25\]]) — propose, evaluate, let the fittest seed the next generation. Knowledge-rich, but may be trapped in local minima and lack the diversity to create novel alternatives.
  - *CEGIS* — synthesizes programs against a correctness specification, refining on counterexamples from a verifier. Ours refines on numerical measurements, with the lessons in memory conceptually analogous to counterexamples.
  - #text(fill: blue)[*Z3-alpha2*] — MCTS explores the space systematically, while an LLM steers it toward promising regions using domain knowledge.
]
