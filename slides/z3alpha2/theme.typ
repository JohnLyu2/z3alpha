// Minimal research-talk theme: open headings, quiet footer, teal accents.
#let ink = rgb("#202A32")
#let blue = rgb("#176E75")
#let orange = rgb("#B67D42")
#let green = rgb("#176E75")
#let muted = rgb("#65727C")
#let paper = rgb("#FCFCFA")
#let text-fonts = ("Helvetica Neue", "Arial", "Liberation Sans")

#let theme(body) = {
  set document(title: "Z3-alpha2: LLM-Guided Monte Carlo Tree Search for SMT Strategy Synthesis", author: "John Lu")
  set page(width: 960pt, height: 540pt, fill: paper,
    margin: (x: 52pt, top: 108pt, bottom: 44pt),
    footer: context {
      set text(font: text-fonts, size: 11pt, fill: muted)
      line(length: 100%, stroke: 0.5pt + rgb("#DCE2E2"))
      v(7pt)
      align(right)[#counter(page).display("01")]
    })
  set text(font: text-fonts, size: 24pt, fill: ink)
  set par(leading: 0.4em)
  set list(spacing: 18pt, indent: 16pt, body-indent: 12pt,
    marker: text(fill: blue, size: 17pt)[•])
  show math.equation: set text(font: "New Computer Modern Math")
  body
}

#let slide(title, body) = {
  pagebreak(weak: true)
  place(top + left, dy: -81pt, stack(dir: ttb, spacing: 12pt,
    text(size: 10pt, tracking: 1.5pt, weight: "medium", fill: blue)[Z3-ALPHA2 / RESEARCH],
    text(size: 30pt, weight: "bold", fill: ink, title),
  ))
  body
}

// A subtle accent edge replaces the old rounded Beamer callout borders.
#let box(body, color: blue) = block(width: 100%, inset: 14pt,
  fill: color.lighten(95%), stroke: (left: 2pt + color),
  breakable: false, body)
#let small(body) = text(size: 19pt, body)
#let note(body) = text(size: 16pt, fill: muted, body)
