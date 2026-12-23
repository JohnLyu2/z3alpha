// Z3-alpha background extracted from exam frames 14–18.
#import "theme.typ": *

#slide[Z3-alpha: Strategy Synthesis as an MDP][
  #grid(columns: (1.1fr, 1fr), gutter: 36pt,
    [
      #text(fill: blue)[*The MDP*]
      #v(12pt)
      #set text(size: 21pt)
      #table(columns: (85pt, 1fr), stroke: none, inset: (x: 0pt, y: 9pt),
        [*State*], [The sentential form built so far],
        [*Action*], [Apply a production to the leftmost nonterminal],
        [*Reward*], [Performance on the training benchmarks, given only at the end],
      )
      #v(12pt)
      #text(fill: blue)[*A simplified grammar*]
      #v(8pt)
      #raw("<S> → <T> <S> | smt\n<T> → simplify | aig", block: true)
    ],
    [
      #text(size: 21pt, fill: blue)[*1 episode = constructing 1 strategy*]
      #v(14pt)
      #align(center)[
        #set par(spacing: 5pt)
        #raw("<S>")

        #text(fill: blue)[↓]

        #raw("<T> <S>")

        #text(fill: blue)[↓]

        #raw("simplify <S>")

        #text(fill: blue)[↓]

        #raw("simplify smt")
        #v(14pt)
        #text(size: 21pt, fill: orange)[$R = "eval"("simplify smt") = 0.6$]
        #linebreak()#note[e.g. 60% of the training instances solved]
      ]
    ],
  )
]

#slide[Z3-alpha: Searching the Strategy Space][
  The goal is the *best-performing* strategy—the derivation with the *highest reward*.
  #v(18pt)
  #let episode(title, steps, reward) = align(center)[
    #set text(size: 21pt)
    #set par(leading: 0.2em)
    #text(size: 20pt, fill: blue, weight: "bold", title)
    #v(12pt)
    #set par(spacing: 5pt)
    #for (i, step) in steps.enumerate() {
      if i > 0 { text(fill: blue)[↓]; parbreak() }
      raw(step); parbreak()
    }
    #v(8pt)
    #text(fill: orange, reward)
  ]
  #grid(columns: (1fr, 1fr, 1fr), gutter: 24pt,
    episode([Search 1], ("<S>", "<T> <S>", "simplify <S>", "simplify smt"), [$R = 0.6$]),
    episode([Search 2], ("<S>", "<T> <S>", "aig <S>", "aig smt"), [$R = 0.7$ ✓]),
    episode([Search 3], ("<S>", "smt"), [$R = 0.4$]),
  )
  #v(6pt)
  #small[#text(fill: blue)[The space is unbounded and each reward costs an expensive benchmark run—we must search _smartly_.]]
]

// Native Typst reconstruction of the exam frame 16 tree and statistics.
#slide[Z3-alpha: What the Search Tree Remembers][
  #small[MCTS *incrementally builds a search tree* that accumulates statistics from previous searches.]
  #v(24pt)
  #grid(columns: (390pt, 1fr), gutter: 30pt,
    block(width: 390pt, height: 230pt)[
      #place(top + left, line(start: (215pt, 25pt), end: (140pt, 100pt), stroke: 1.4pt + blue))
      #place(top + left, line(start: (245pt, 25pt), end: (325pt, 100pt), stroke: 1.4pt + blue))
      #place(top + left, line(start: (115pt, 125pt), end: (55pt, 200pt), stroke: 1.4pt + blue))
      #place(top + left, line(start: (150pt, 125pt), end: (230pt, 200pt), stroke: 1.4pt + blue))
      #place(top + left, dx: 200pt, dy: 0pt, text(size: 23pt)[`<S>`])
      #place(top + left, dx: 83pt, dy: 101pt, text(size: 23pt)[`<T> <S>`])
      #place(top + left, dx: 310pt, dy: 101pt, text(size: 23pt)[`smt`])
      #place(top + left, dx: 5pt, dy: 202pt, text(size: 21pt)[`aig <S>`])
      #place(top + left, dx: 190pt, dy: 202pt, text(size: 21pt)[`simplify <S>`])
      #place(top + left, dx: 70pt, dy: 42pt, note[$N = 9, Q = 0.62$])
      #place(top + left, dx: 272pt, dy: 42pt, note[$N = 3, Q = 0.40$])
      #place(top + left, dx: 0pt, dy: 149pt, note[$N = 2, Q = 0.51$])
      #place(top + left, dx: 199pt, dy: 149pt, note[$N = 7, Q = 0.68$])
    ],
    [
      #set text(size: 22pt)
      - Every edge, i.e. a state–action pair, carries a *visit count* $N$ and a *value estimate* $Q$ from previous searches.
      - *Exploit*: high $Q$.\ *Explore*: low $N$.
      - Each search uses these statistics, then *updates* and *extends* them.
    ],
  )
]

// Exam frame 17's three overlays become three ordinary PDF pages.
#slide[Z3-alpha MCTS: Selection][
  #grid(columns: (400pt, 1fr), gutter: 30pt,
    [#image("figures/mcts-strategy-select.drawio.png", width: 400pt)
      #v(12pt)
      #small[*First choice at the root*]
      #v(10pt)
      #text(size: 19pt)[
        `<T> <S>`: UCT = 0.62 + 0.26 = *0.88* ✓\
        `smt`: UCT = 0.40 + 0.46 = 0.86
      ]
    ],
    [
      #text(fill: blue)[*Selection*]
      #v(12pt)
      #text(size: 22pt)[From the root, the *tree policy* walks the tree already built, until reaching an unexpanded or terminal state.]
      #v(18pt)
      #text(size: 22pt)[A common tree policy maximizes *UCT*:]
      $ "UCT" = underbrace(Q, "exploit") + underbrace(c sqrt(frac(ln N_("parent"), N)), "explore") $
      #note[$c$: exploration constant]
    ],
  )
]

#slide[Z3-alpha MCTS: Expansion and Rollout][
  #grid(columns: (515pt, 1fr), gutter: 28pt,
    image("figures/mcts-rollout.drawio.png", width: 515pt),
    [
      #v(26pt)
      #text(fill: blue)[*Expansion & rollout*]
      #v(14pt)
      The selected leaf is expanded, and a *rollout policy*—usually random—completes the derivation, yielding a full strategy.
    ],
  )
]

#slide[Z3-alpha MCTS: Evaluation and Backup][
  #align(center)[#image("figures/mcts-backup.drawio.png", height: 274pt)]
  #v(14pt)
  #small[*Backup.* The strategy is *evaluated* on the training benchmarks, and the reward $R$ is propagated back along the path just taken, updating $N$ and $Q$ on every edge.]
]

#slide[Z3-alpha: Parameters and Branches][
  #small[Two heuristics keep the search tractable when every evaluation costs an expensive benchmark run:]
  #v(28pt)
  - #text(fill: blue)[*Layered search*] — treats *parameter* selection as a separate, localized optimization problem, instead of expanding the search tree.
  #v(14pt)
  - #text(fill: blue)[*Staged search*] — first searches only for high-performing *non-branching* strategies, then composes *branched* ones from them, reusing the first stage’s cached evaluations.
]
