
#let seminararbeit(
  title: "Exposé",
  author: "ChecksMc",
  subject: "Kunst: Neue Medien",
  cohort: "2026/2028",
  kind: "Exposé",
  toc: true,
  declaration: true,
  ai-used: false,
  body,
) = {
  // ---------------------------------------
  // Document metadata
  // ---------------------------------------
  set document(
    title: [#title],
    author: author,
  )

  // ---------------------------------------
  // Page layout
  // ---------------------------------------
  let first-numbered-page = if toc { 3 } else { 2 }

  set page(
    paper: "a4",
    margin: (
      top: 3cm,
      bottom: 2.5cm,
      left: 3cm,
      right: 4cm,
    ),
    numbering: "1",
    footer: context {
      let n = counter(page).get().first()
      if n >= first-numbered-page {
        align(center, counter(page).display("1"))
      }
    },
  )

  // ---------------------------------------
  // Typography
  // ---------------------------------------
  set text(
    font: "Libertinus Serif",
    size: 12pt,
    lang: "de",
    fill: black,
    top-edge: 0.8em,
    bottom-edge: -0.2em,
  )

  // 18 pt baseline distance at 12 pt size
  set par(
    justify: true,
    leading: 0.5em,
    spacing: 0.6em,
  )

  // ---------------------------------------
  // Headings
  // ---------------------------------------
  set heading(numbering: "1.")

  show heading.where(level: 1): set text(
    size: 12pt,
    weight: "bold",
  )

  show heading.where(level: 2): set text(
    size: 12pt,
    weight: "bold",
  )

  show heading.where(level: 3): set text(
    size: 12pt,
    weight: "medium",
  )

  // ---------------------------------------
  // Title page
  // ---------------------------------------
  align(center)[
    #text(weight: "bold")[GYMNASIUM OTTOBRUNN]

    #v(1.2cm)
    Seminarfach #subject

    #v(1.2cm)
    #kind

    #v(1.2cm)
    #text(size: 15pt, weight: "bold")[#title]
  ]

  v(1.8cm)

  grid(
    columns: (3.3cm, 1fr),
    row-gutter: 0.5cm,
    [Verfasser/in:], [#author],
  )

 
  // ---------------------------------------
  // Table of contents
  // ---------------------------------------
  pagebreak()

  if toc {
    outline(
      title: [Inhaltsverzeichnis],
      depth: 3,
    )
    pagebreak()
  }

  // ---------------------------------------
  // Main document
  // ---------------------------------------
  body
}
