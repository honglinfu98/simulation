# SS2P2 paper, archived 2026-11-19 (before the interference-channel model)

Snapshot of `paper/` as committed at `5cd534e` (2026-11-15, "Paper: wash-trading and
Fano-gap sections, appendix split, new tables and figures"). It was taken before
Sections 3.3-3.4 were rewritten for the interference-channel model (`intf-full`,
z_max = 14).

- **Model described:** SS2P2 with the bounded rate head at z_max = 6, no interference
  channel, right-endpoint compensator, thinning with the 200-proposal cap.
- **Contents:** every tracked file of `paper/` at that commit (91 files), plus `data/`,
  the results JSON behind the tables and figures. Git ignores `data/`, so this folder
  is its only copy besides `paper/data/`.
- **PDF:** `main.pdf` is the committed 29-page build. Running `latexmk -pdf main.tex`
  in this folder reproduces it (same text, 29 pages, no unresolved references; checked
  2026-11-19).
- **Not included:** `build/` and LaTeX auxiliary files.
- **Git:** this folder is untracked. The sources can also be recovered with
  `git show 5cd534e:paper/<file>`.
