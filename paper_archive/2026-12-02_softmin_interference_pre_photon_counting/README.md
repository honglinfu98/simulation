# SS2P2 paper, archived 2026-12-02 (before the paper was rewritten around the photon-counting model)

Snapshot of `paper/` as it stood on 2026-12-02, before the paper was rewritten to document
only the centred photon-counting model (the code's `mimic2` with `--mimic2-bg-centre`) and
its one experiment. The rewrite dropped the results and evaluations of every earlier
experiment from `main.tex`; this folder is the last paper that contains them.

- **Model described:** SS2P2 with the softmin-bounded rate head and the interference
  channel (`intf-full`, z_max = 14, per-gap quadrature, exact thinning under the constant
  ceiling). Section 4 reports it on Coinbase ETH, 1-7 January 2026, 62 event types.
  Appendix B is the three-asset benchmark of the earlier configuration, Appendix C the
  Fano-gap study, Appendix D the wash-trading study, and Appendix E specifies the
  photon-counting rate as a variant that was "specified, not trained".
- **Contents:** every file of `paper/` except `build/` and the LaTeX auxiliary files
  (`.aux`, `.log`, `.out`, `.bbl`, `.blg`, `.fls`, `.fdb_latexmk`). `data/` is included;
  git ignores it.
- **State against git:** commit `c407636` plus the uncommitted paper changes of
  2026-11-29 (`section/photon_counting.tex`, one line in `main.tex`, two lines in
  `section/conclusion.tex`, additions to `references.bib` and
  `MATHEMATICAL_CLAIMS_CHECK.md`).
- **PDF:** `main.pdf` is the 36-page build of 2026-11-29 (main text ends on page 10).
- **Git:** this folder is untracked.
