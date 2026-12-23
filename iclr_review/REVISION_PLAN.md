# SS2P2 (ICLR 2027, submission 10589): revision plan

Written 11 Nov 2026. Sources: the three official reviews, the submitted PDF
(`iclr_review/10589_SS2P2_A_STABLE_STATE_SPA.pdf`), the new draft in `paper/`
(Fano-gap and wash-trading sections, tables, appendices), `note.md`, the code and
run logs in this repo, and the data and code on the cluster
(`/SAN/medic/TFOW`, `~/volume-set-mtpp`).

## 1. Bottom line

| Reviewer | Rating | Confidence | Soundness | Presentation | Informativeness |
|---|---|---|---|---|---|
| u8C3 | 2 (weak rejection) | 3 | 1 | 2 | 1 |
| qLsX | 1 (clear rejection) | 4 | 1 | 1 | 1 |
| iGDJ | 2 (weak rejection) | 3 | 2 | 2 | 2 |

The author–reviewer discussion closes on **18 Nov 2026**; final decisions are due
16 Dec (iclr.cc/Conferences/2027/Dates, read 11 Nov).

The reviewers do not dispute the idea. They dispute the evidence, on four points:

1. **Attribution.** SS2P2 is the only model trained with carried state and the only
   one whose heads read the full hidden state, so the paper cannot say the bounded
   head is what makes calibration work (iGDJ).
2. **Fairness.** S2P2 was modified and trained on a budget unlike its published
   recipe; SAHP was exempted from calibration; parameter counts and inputs are not
   reported (qLsX, iGDJ).
3. **Scale and splits.** Seven days, three assets, one venue, three seeds, and a
   per-day 70/15/15 split that puts later calendar time in training than in most of
   the test set (qLsX, iGDJ).
4. **What "realistic" was measured on.** No price-level evaluation, no MarS
   baseline, no equities (u8C3); all 36 best/runner-up intervals overlap, heavy
   tails and the Fano gap are missed (iGDJ).

My read: scores of 2/1/2 with two soundness scores of 1 will not turn into an
accept in one week, and most of what is asked is new experiments. The useful move
is to answer during the discussion what existing results already answer (Section
8, about a day of work), and to treat the real target as a resubmission built on
the new draft. Much of the requested evidence already exists in the repo or on
the cluster and was simply not in the submitted nine pages:

- a single-seed 2×2 of {S2P2, SS2P2} × {cold start, TBPTT} on Gemini ETH
  (`docs/RESULTS.md`), which bears directly on point 1;
- a book-replay realism suite run across the 54-arm benchmark
  (`paper/data/realism.json`, `paper/tables/tab_realism_*.tex`,
  `docs/realism_report_2026-07-15.pdf`), and the recorded mid-price in every
  built event row (`lob_state.mid`);
- a MarS-style order model already re-implemented for crypto on the cluster
  (`~/volume-set-mtpp/src/volume_set_mtpp/mars/`), smoke-trained only;
- the linear-ground model of the new Fano section, which closes the dispersion gap
  to within a factor of two and calibrates at κ ≈ 1.01–1.02;
- 31 days of Coinbase raw data for six assets, and eleven months of built Binance
  events, on the project store. The paper used 7 of the 31 days.

Decision recorded on 11 Nov: **no extension to cash equities.** The stock-market
request is answered by narrowing the claim (item F below).

## 2. What each reviewer asked, and where we stand

Priority: P0 = a resubmission cannot go out without it; P1 = strongly advised;
P2 = optional.

| # | Issue | Raised by | Already in hand | Missing | Pri. |
|---|---|---|---|---|---|
| A | Stability gain not attributable to the heads (TBPTT and readout width confounded); "bounded vs unbounded" is really "closed-form vs weight-dependent bound"; failures are κ-sensitivity, not explosions | iGDJ W1, Q1 | Gemini-ETH 2×2 (single seed): TBPTT changes structure, not rate; SS2P2 calibrates with and without TBPTT (k = 0.386 both). Cap-9 control on the 4096/48 recipe | S2P2 + TBPTT, SS2P2 without the cap, readout-width control, on Coinbase with 3 seeds | P0 |
| B | Unfair comparison: modified S2P2, different epochs, published protocol not followed, SAHP on a different protocol; inputs, training, parameter counts | qLsX W3, Q1; iGDJ W2 | `S2P2_pub` port verified value-level against the official code | Converged-budget evidence, published-style recipe, parameter/input table, SAHP calibration attempt, port validation on a public benchmark | P0 |
| C | Seven days, three assets, one venue, three seeds; per-day split leaks | qLsX W1, W2, Q2, Q3; iGDJ W2 | Raw Coinbase Jan 2026 for 6 assets; Feb–Mar 2026 for BTC/ETH/SOL fetched 11 Nov; Kraken Oct 2026 events; Binance events for Jul 2025 – Jun 2026 | Event construction for the new days; day-level split; retrain; 5 seeds | P0 |
| D | No price-level evaluation | u8C3 W2, Q2 | Book-replay engine and realism suite on 54 arms; recorded mid in every event row; `price_facts_v2.py`, `orderbook_facts.py` | Sizes for simulated events; price metrics on the recorded mid; results in the paper | P0 |
| E | MarS not compared | u8C3 W1 | Own MarS-style replication (tokenizer, order model, roll-out with matching engine, price stylized facts); Binance tokens | Full training on the benchmark splits; evaluation under our protocol | P1 |
| F | No stock markets | u8C3 W3, Q1 | — | Reframe to crypto LOBs (decision: no equities) | P0 (text) |
| G | Simulation evidence weak: intervals overlap, heavy tails missed, Fano gap, F0 floored by the val–test rate mismatch | iGDJ W2 | Linear-ground model (Fano within 2×, κ ≈ 1.01–1.02) | More seeds; day-level split removes the time-of-day part of the F0 floor (rate drift remains, item C); clean selection of n*; a parametric baseline for the ground | P0 |
| H | Does the cap suppress real bursts and explain part of the Fano gap? | iGDJ Q2 | "Post-event intensity sits at the ceiling in every burst"; z_max = 9 did not hold the dispersion | Real peak-rate quantiles against κλ̄; clipping fractions | P0 (cheap) |
| I | Why not an exact or quadrature compensator in training? | iGDJ Q3 | Global MC compensator collapsed (negative result); the linear ground has an exact compensator and lands at κ ≈ 1 | Per-gap quadrature run for SS2P2 | P1 |
| J | "Five of twelve" in the abstract vs "13 of 36" in Section 4.3 | iGDJ Q4 | Both counts are correct but count different things | One count, defined, everywhere | P0 (text) |
| K | Hard to follow | all (presentation 2/1/2) | — | Restructure; the new draft has about 21 pages of main text against a 9-page limit | P0 |
| L | "Learned little or nothing new" | u8C3, qLsX | Fano diagnosis, exact separation of ground and marks, tower results, interference note | Lead with the finding, not the head | P0 (framing) |

Things iGDJ liked and the revision must keep: the calibratability result with its
stated mechanism; the simple, exact construction; and the plain statement of what
boundedness does not imply.

## 3. Work items

### A. Attribution of calibratability (iGDJ W1, Q1)

The reviewer's reading is correct on all three counts, and the text should adopt
it rather than argue. S2P2's rate is bounded for fixed weights because `h_t` is
LayerNorm-normalized, so the difference is a closed-form, weight-independent
ceiling against a weight-dependent one. No roll-out in the paper explodes: the
uncapped decoders run hot (the published-configuration port 14–19× at κ = 1) and
SAHP collapses to under half the real rate. "Drift or explode" in the abstract
and "prevents explosion" should become "cannot be calibrated", which is what was
observed.

Evidence in hand (`docs/RESULTS.md`, Gemini ETH, seq 1024, one seed):

| pair | overall NLL | sim rate (real 3.48) | clus_re | retACF_re |
|---|---|---|---|---|
| S2P2 cold → TBPTT | 1.386 → 1.295 | 27.6 → 28.0 | 14.9 → 0.12 | 26.8 → 0.43 |
| SS2P2 cold → TBPTT | 1.672 → 1.428 | 22.4 → 23.6 | 9.8 → 8.2 | 17.6 → 9.3 |

TBPTT moved prediction and temporal structure and left the free-running rate
alone, and both SS2P2 checkpoints calibrated to the same k = 0.386. That suggests
TBPTT is not what makes SS2P2 calibratable. It is one seed on a different venue,
and the calibration of S2P2 + TBPTT was never tested, so it does not settle the
point.

Runs needed, on the existing 7-day Coinbase benchmark so they are comparable with
Table 1 (3 assets × 3 seeds each, same calibration protocol):

| Arm | Change from the reported arm | How |
|---|---|---|
| A1 | S2P2 + TBPTT | add `--tbptt` to the `s2p2` arm of `scripts/multi_asset_cbse.sh` (TBPTT already supports S2P2-family decoders) |
| A2 | SS2P2, cold start | drop `--tbptt` from `ss2p2-full` |
| A3 | SS2P2, no cap | `--ss2p2-wnorm-cap 30` (softmin inactive, gate and tanh kept); sample by inversion, since the ceiling is no longer tight |
| A4 | Readout width | SS2P2 heads reading half of `h_t` each, or S2P2 reading all of it. Needs a small change in `volume_set_mtpp.py` (`half_h_size` split) |
| A5 (P2) | No gate; ς initialized at 1 | code change in `ss2p2_decoder.py` |

Report for every arm: checkpoints passing verified calibration, whether the κ
ladder is monotone, probe-to-verification mismatch, and the local slope
d log r / d log κ at the calibrated κ. The slope is the quantity the mechanism in
Section 3.4 of the paper is about, and it is not reported today.

How to read the outcomes:

- A1 still fails and A3 fails: the cap is what matters, and the claim stands.
- A1 passes: carried-state training is enough for an uncapped head, and the
  claim changes to match.
- A1 fails and A3 passes: neither is the cause, and A4–A5 (readout width, gate,
  initialization) decide.
- A2 fails: SS2P2 itself needs carried-state training, which the Gemini run
  argues against.

All of these are publishable. The second and third change the story.

### B. Fair comparison (qLsX W3, Q1; iGDJ W2)

1. **Budget.** Show validation-loss curves for every model at the shared budget
   and extend all of them (12 → 24 → 48 epochs) until each plateaus. The 4096/48
   control (the same number of updates, four times the passes over the data)
   raised SS2P2's own accuracy by 0.4 pp, so at least one model is not at a
   plateau in Table 1. A reviewer who sees `S2P2_pub` ETH NLL spanning 0.28–9.1
   across seeds will assume it is under-trained, and the paper currently agrees.
2. **Published recipe for `S2P2_pub`.** Train it once the way its authors do
   (their learning rate, Monte Carlo compensator, training to a validation
   plateau) next to the shared-protocol arm, and report both.
3. **Port validation.** Reproduce one published S2P2 number on a public benchmark
   with the port. This answers "is the bad performance due to insufficient
   training or a faulty port" directly.
4. **One protocol for every model.** Attempt calibration for SAHP and report the
   failure as a result. The current exemption (`SF_CAL=""`) is the "different
   protocol" qLsX points at.
5. **A table of what each model gets**: parameters, inputs (type, Δt, book
   state), state carried or not in training and in roll-out, compensator in
   training, sampler. PCT-LSTM runs without its market-state input; give its
   teacher-forced prediction with that input as an extra row.
6. **Small, equal tuning.** Three learning rates per model, selected on
   validation.
7. **TBPTT for the baselines.** `--tbptt` currently requires an S2P2-family
   decoder. NHP + TBPTT needs a state hand-off for the CT-LSTM. P1.

### C. Data scale and splits (qLsX W1, W2, Q2, Q3; iGDJ W2)

The current split cuts each day 70/15/15. Three consequences, all of which the
reviewers noticed or would:

- training days 2–7 lie later in calendar time than the test segments of earlier
  days;
- every test segment is the last two to six hours of a UTC day and every
  validation segment is the slice before it, so each split sees one part of the
  daily cycle;
- that time-of-day difference is the validation–test rate mismatch (ETH 47.9 vs
  34.9 ev/s) that floors F0.

Replacement: a day-blocked chronological split in which every split holds whole
24-hour days.

| Split | Days | Purpose |
|---|---|---|
| Train | 1–17 Jan 2026 | fit |
| Validation | 18–24 Jan | checkpoint selection, κ, n* |
| Test | 25–31 Jan | all reported numbers |
| Out-of-time | 15–21 Feb and 15–21 Mar 2026 | frozen checkpoints, no refit |

This answers the leakage objection, removes the time-of-day confound, triples
the training data, and gives a test set that is seven full days. The out-of-time
weeks answer "longer periods" without tripling the event-construction bill
again. If compute allows, train on January and February and test on March.

The first version of this plan had train 1–21 Jan, validation 22–24 Jan and
out-of-time weeks 1–7 Feb and 1–7 Mar. Three things changed after the data were
read row by row (`DATA_COVERAGE.md`, Sections 4 and 5).

1. **The out-of-time weeks moved.** The provider's feed has outages. On 1 Feb
   the raw files stop at 16:15 on every venue, and on 2 Feb the Coinbase files
   start between 04:46 and 07:16; 2 Mar has a hole of nearly two hours. The
   first week of February loses 11% of its time and the first week of March
   1.9%. 15–21 Feb and 15–21 Mar lose 24 and 15 minutes, and like 25–31 Jan
   they run Sunday to Saturday.
2. **Validation is a whole week.** Weekdays are 1.6–1.9 times weekend days in
   January. With validation on 22–24 Jan the test week would run at 1.5–1.6
   times the validation rate, more than the ETH mismatch of the current split
   (47.9 against 34.9 ev/s, 1.37 times). With whole weeks each block holds one
   weekend.
3. **The F0 floor does not go away by itself.** The end of January was busy, so
   the test week still runs at 1.3–1.5 times the validation week: about 56, 59
   and 29 ev/s against 38, 45 and 21 for BTC, ETH and SOL. The out-of-time
   weeks are closer, at 0.9–1.4 times. F0 is therefore reported two ways on
   every test block: with κ frozen from validation, and with the target rate
   taken from the day before the block, which uses no test data. The second
   number separates rate drift from model error.

The rates for unbuilt days are estimates from raw order-book size, which tracks
the event count within 10% on the 21 built days.

Mask the feed outages in every block. January loses 152 minutes over 16 days,
and after each restart of the feed the constructor stamps the trades of the
pause as one block of market orders (`DATA_COVERAGE.md`, Section 4). On the
built week that is 0.2% of the time and 0.3–0.5% of the market orders, so the
submitted numbers are barely touched. The blocks are artificial bursts all the
same, and X1 should drop them before it measures real ones.

Assets and venues, in order of cost:

1. BTC, ETH, SOL on Coinbase, January 2026 in full (raw on disk; days 8–31 need
   event construction).
2. XRP, DOGE (USDT) and BNB (USD) on Coinbase, January 2026 (raw on disk; thinner
   books, cheaper to build). Run SS2P2, the linear ground, and the two strongest
   baselines.
3. A second venue from data already built: Kraken BTC, ETH, XRP, October 2026
   (14, 23 and 23 days of events; SS2P2 reference checkpoints exist from the wash
   arm). The Kraken feed is down 4–5% of the time and 4–5% of the market orders
   of these pairs sit in restart blocks, so mask the restarts first
   (`DATA_COVERAGE.md`, Section 4).
4. Binance BTC/ETH/SOL, 1 Jul 2025 – 8 Jun 2026, is built, but the feed is
   batched (7–9 events per record on average, at 100 ms stamps), so it is a
   long-horizon robustness check and not a second tick-level benchmark. It also
   has holes: three empty day files, four or five partial days per asset around
   1 Feb and 16–25 Mar 2026, and more than an hour of silence in total on
   13–17 days per asset (`DATA_COVERAGE.md`, Section 4). Exclude or mask those
   days.

Seeds: five training seeds instead of three, per-seed values in the appendix, and
paired comparisons over roll-out sequences in place of t-intervals over three
numbers.

Risks to check before committing:

- Loader memory at 17 training days (the 7-day BTC run uses `tmem=32G`), and
  that the tensor cache is built per day. The evaluation cache of a 7-day set is
  already 11.8 G for BTC.
- Build time. `scripts/build_events_day.sh` notes about 20 hours for a dense
  January day and allows 36. By raw size the largest day in 8–31 Jan is 1.3–1.4
  times the largest day built so far, and the two out-of-time weeks stay at or
  below that, so 36 hours should hold; check it on the first array. 5–6 Feb are
  2.1–2.9 times the largest built day and would not finish. The Binance builds
  of those two days came out as empty files (`DATA_COVERAGE.md`, Section 6).

### D. Price-level evaluation (u8C3 W2, Q2)

What exists:

- `volume_set_mtpp/evaluation/book_replay.py`: a deterministic engine that turns
  a typed event stream into book states and a mid-price.
- `realism.py`: ten metric families, including spread, imbalance, mid returns at
  10 ms–10 s and price-change inter-times, already run on every calibrated
  checkpoint of the 54-arm benchmark (`S2P2_pub` is not in that suite yet).
- `price_facts_v2.py` and `orderbook_facts.py`: real returns read from the
  recorded book, an engine-fidelity check, signature plot, |r| autocorrelation,
  price paths.
- Every built event row on Coinbase, Kraken and Binance carries
  `lob_state = {asks, bids, imbalance, mid, state}`, so the real mid-price needs
  no proxy.

What the July report admits, and the reviewer would find: its "mid return" rows
use the signed-order-flow proxy, because a replayed mid barely moves when the
simulator emits no sizes and the engine falls back to depth/5.

Plan:

1. Give simulated events a size: sample from the empirical size distribution
   conditional on type and level, or train the existing `--volume-head`. Sampling
   is enough for the first pass and keeps the model unchanged.
2. Seed the book from the recorded snapshot at the roll-out start and replay.
   Replay the real stream through the same engine and report the tracking error
   against the recorded mid as the engine-fidelity row.
3. Report on the mid-price: return distribution at 1 s, 10 s and 60 s (KS, W1,
   kurtosis, Hill index), return autocorrelation, |r| autocorrelation and its
   decay, the volatility signature plot, spread, price-change inter-times, and
   the sign-return response function. This is the LOB-Bench set and overlaps the
   eleven facts MarS reports.
4. Say plainly where a row carries no information (the spread at a one-tick
   book).

For the rebuttal, the existing table can be posted as interim evidence if it is
labelled as a proxy.

### E. MarS baseline (u8C3 W1)

MarS as published cannot be run on this data. As of its README on 11 Nov 2026
(github.com/microsoft/MarS), the repository releases the engine and three small
pretrained order models (2M, 5M and 10M parameters; the 19M to 1.02B models are
marked as not released) and describes no training code. The paper trains on
order-level data for the 500 most liquid Chinese stocks, 2017–2023. Our data are
L2 crypto books on a different tick and lot regime.

What can be done, and is half built: a MarS-style order model trained on our
data. On the cluster, `~/volume-set-mtpp/src/volume_set_mtpp/mars/` holds a
tokenizer (6 order types × 32 price × 32 volume × 16 interval bins, plus ten LOB
slots), a LLaMA-style causal order model adapted from the MIT-licensed MarS code,
a roll-out loop with an aggregate-volume matching engine that writes events in
our schema, and price stylized facts on the mid. It has only been smoke-trained
(55.7M parameters, 600 steps, validation loss 6.48 against a uniform 11.50).

Plan: port the module into this repo, tokenize the Coinbase events under the
day-level split, train one size-matched and one larger model, and score it with
our protocol: free-running rate and drift (it has no κ), the Fano curve, the
price facts of item D, and next-type accuracy. Its time likelihood is over 16
interval bins, so it is not comparable with a density NLL and should be reported
separately. Call it "MarS-style order model, our reimplementation, trained on our
data", never "MarS".

### F. Stock markets (u8C3 W3, Q1)

Decision: no cash-equity experiment. The response is to stop claiming more than
was tested.

- Title, abstract and introduction say "crypto limit order books".
- Limitations state that equities were not tested and why the result may not
  carry over: the events are inferred from L2 updates and not from an order-level
  feed, the markets run continuously with no auctions or sessions, and tick
  regimes differ.
- The model has no crypto-specific component. Say so once, as a statement about
  design and not about evidence.

Optional and inside the current scope, if wanted later: Binance lists tokenized
equity pairs (`aaplbusdt`, `tslabusdt`, `nvdabusdt`, `spybusdt` and others) in the
same feed from July 2026. Nothing was downloaded for this.

Expect u8C3 to stay unconvinced on this point.

### G. Simulation quality (iGDJ W2)

The reviewer's summary, "a simulator that calibrates reliably, not a more
realistic one", is fair for the submitted paper. The new Fano section is the
answer, with four conditions:

1. **Select n* on validation only.** The section chooses n* by minimizing the
   log-Fano error through the stylized-fact estimator and then reports the Fano
   curve. Fit it against validation-day real curves and report against test-day
   curves, and say so in one sentence. The BTC paragraph already hints that the
   tuning reference and the final real curve differ; make that a stated protocol.
2. **Add the classical baseline.** With a type-blind linear ground, the arrival
   process is a scalar Hawkes process with six exponentials fitted by Kirchner's
   regression. A reviewer will ask what the neural network adds. The answer has
   to be measured: the same ground with (a) stationary empirical marks and (b)
   first-order Markov marks, against the neural mark head, on type accuracy,
   transition distances, and the signed and price-level statistics.
3. **Put the linear ground in the main tables**, with prediction, calibration and
   the full fact battery, for the same seeds and splits as every other model.
4. **Finish the open rows.** The SS2P2 ETH Fano row and the SOL intermediate
   scales are still read off a figure (`AUTHOR ACTION` in `fano_gap.tex`); BTC
   needs the half-step to n = 0.99.

Heavy tails stay missed (excess kurtosis BTC 47 vs 88, ETH 7 vs 35, SOL 22 vs
163). Keep that as a stated limit.

### H. Does the cap clip real bursts? (iGDJ Q2)

Pure analysis on existing data and checkpoints, about a day:

- quantiles (99, 99.9, max) of the real arrival rate in 100 ms and 1 s windows,
  divided by κλ̄, per asset;
- the share of real 1 s windows above κλ̄, and the share of simulated time with
  λ > 0.9 λ̄;
- the injection response binned by pre-event intensity.

Expectation, to be checked: the cap does bind. A real Fano factor of 55 at 1 s on
BTC at 38 ev/s puts the standard deviation of 1 s counts near 46, so a
three-sigma second runs at about 4.6 times the mean, and κλ̄ is 5–6 times the
mean. The honest answer is then "yes, it clips, and that is part of the
short-scale gap; lifting it to z_max = 9 did not restore the dispersion, because
the likelihood misallocates the excitation spectrum; the linear ground removes
both". That is the argument of Section 5 of the new draft and it fits in two
sentences of a rebuttal.

### I. Compensator in training (iGDJ Q3)

Three facts answer most of it:

- the unbiased global Monte Carlo compensator was tried and collapsed both models
  under gradient clipping and Adam (mean rescaled gap 2.24 → 0.35, free-running
  rate 30 → 0.05 ev/s); this is a recorded negative result;
- the right-endpoint rule is not the whole inflation: intensity mass is
  over-charged about 2×, and closed-loop feedback compounds it to 2.6–5.9×;
- the linear ground has a closed-form compensator and a pinned mean, and its
  calibration multiplier is 1.01–1.02 on every checkpoint. With an exact
  compensator the calibration step is nearly a no-op.

Run for completeness: SS2P2 with a deterministic per-gap quadrature (or one
stratified sample per gap) on SOL, three seeds; report κ, the mean rescaled gap
and NLL.

### J. The two counts (iGDJ Q4)

"Five of twelve" counts facts on which SS2P2 has the lowest error on average over
assets (F3, F4, F8, F9, F11). "13 of 36" counts asset–fact cells. Use the cell
count, define "lowest error" where it first appears, and attach "no cell is
significant at three seeds" to every use. In the resubmission, replace "leads"
with mean rank and a paired test.

### K. Presentation

- One claim per paper (Section 5).
- Three models share the name S2P2. Rename by what they are: `S2P2-pub`
  (published configuration), `S2P2-fac` (factorized, uncapped), and the proposed
  model.
- Move protocol detail (probe counts, tolerances, force-accept rule, quadrature
  grids) to the appendix and keep one protocol figure.
- Redraw Figure 1. The current image shows one book update as two arrivals and
  swaps the LO and CO colours (`AUTHOR ACTION` in `method.tex`).
- Symbols: κ, ς, λ̄, z_max, (P1)–(P3), (G1)–(G4), n, n*, ω. Add a notation table
  and drop the labels that are used once.

## 4. Folding in the new draft and the notes

### 4.1 Fano gap and the linear ground (`paper/section/fano_gap.tex`)

This is the strongest new material and it answers iGDJ W2, Q2 and Q3. It also
changes what the paper is about. The best simulator is no longer the
softmin-capped head; it is a linear Hawkes ground with neural marks. The paper
should be organized around the design both models share:

> a ground intensity whose stability property is available in closed form,
> multiplied by a mark head on the simplex that cannot change the total rate.

The capped neural head (exact ceiling, exact thinning, best prediction) and the
linear ground (exact branching ratio, pinned mean, exact compensator, correct
dispersion) are two instances. The finding worth leading with is the diagnosis:
near criticality the likelihood is almost flat in the branching ratio while the
asymptotic Fano factor 1/(1−n)² doubles to quadruples per 0.01 in n, so maximum
likelihood cannot be expected to learn dispersion, and a count-covariance
estimator has to set it. That is new information, which is what two reviewers
said the paper lacked.

Still to do: the four conditions under item G; the 2 pp accuracy loss on BTC and
ETH (the gate that fixes it reopens the marks-to-rate path and spreads the 50 s
Fano factor from 119 to 1129 across seeds); and the exact-thinning argument,
which for the linear ground is replaced by the monotone bound (G4).

### 4.2 Wash-trading detection (`paper/section/wash_trading.tex`, note 1)

What it adds for the reviewers: a use of the fitted compensator that prediction
and simulation tables do not show, a second venue (Kraken), thirteen pairs and
fourteen days. It is also the only place the paper can test the
manipulation-footprint reading of the per-asset pattern in the appendix.

What it costs: about nine pages in the main body of a draft that is already
twelve pages over the limit, a study without ground truth, and a second subject
for reviewers who already found the paper hard to follow.

Recommendation: keep it in this paper as an application section of about
three-quarters of a page (the realized-path statistics, the recall table, one
detected listing, the control comparison), with the catalogue, worked sequences,
listings and per-pair table in the appendix. The alternative is to move the whole
study to the companion detection manuscript. Section 9 lists this as an open
decision.

Next steps that strengthen it either way. The first three use the suspect-token
data fetched on 11 Nov (Section 7.2):

- **Days after the screen.** The ten pairs were chosen on 29 Oct. Kraken data for
  all ten now run to 9 Nov, which gives eleven days that played no part in the
  choice. If the 0.143 s and 0.50 s insert-then-fill streams and the one-size
  clocked bots are still there, that is a replication on unseen days, which the
  current 14-day design cannot offer. It also answers, for this section, the
  "seven days" objection the reviewers raised for the benchmark.
- **A long reference history for six pairs.** CFG, ZRX, FLUX, SXT, DEEP and PLUME
  now have Kraken books from 1 Jan 2026. The reference model can be trained on
  months that precede October instead of the week before the suspect days, so a
  practice that runs every day is no longer normalized away, and the onset of
  each signature can be dated.
- **Clean-venue reference.** The section lists this as open. Coinbase books and
  trades for CFG, PLUME, PRO, SXT and ZRX are on disk for all of 2026 to 9 Nov,
  ZAMA from 2 Feb and DEEP from 11 Feb. Build the events and run the same
  detector; a signature on Kraken that is absent from Coinbase for the same asset
  on the same days is much stronger than a comparison with the pair's own
  reference days. FUN, FLUX and SPACE have no Coinbase listing.
- **Controls for the new days.** Fetch Kraken BTC, ETH and XRP for 30 Oct – 9 Nov
  before scoring the post-screen days, or the control comparison stops at 29 Oct.
- **Mask the Kraken feed restarts before reading any result.** The provider's
  Kraken feed restarts about 90 times a day, on all pairs at once, and after
  each restart the constructor stamps every trade of the pause as a market order
  at one instant (1,129 of them after a 22-minute pause on BTC on 28 Oct). The
  load is uneven across the design. The feed is down 6.7% of the time on the
  training days, 1.8% on the reference days and 4.7% on the suspect days, and
  the share of the suspects' market orders that sit in such blocks is 5.8%,
  1.3% and 2.5%. The study reads a change between reference and suspect days,
  so this has to be ruled out before any signature is reported. Drop the block
  rows and the pauses on every pair, check each listed episode against them,
  and report the masked share. The restarts are listed in
  `iclr_review/data_coverage/FEED_RESTART_LIST.tsv` (`DATA_COVERAGE.md`,
  Section 4). A cleaner fix is in the constructor: at a snapshot, do not emit
  the trades of the pause, and record the pause as a gap.
- Re-time the worked sequences to each pair's own clock, so recall on the liquid
  controls is meaningful.
- Model size as a mark, so the matched rules become likelihood terms.
- Keep the wording "signature, not proven wash trade" wherever a named pair
  appears.

### 4.3 A more expressive state-space model with longer memory (note 3; commit `269fc66`)

The tower experiments are a result, and a useful one for the argument:

- Towers that drive the rate transfer badly to closed loop (calibration transfer
  +360 to +480%) and under-disperse (the commit's Fano@50s column reads
  0.04–0.23, where the linear ground reads 1.07). The same towers on the marks
  transfer at +32%.
- `dec-s2p2`, with disjoint parameter blocks for rate and marks, is the best mark
  model measured on SOL (perplexity 19.68 against 23.84 for the next), and its
  separation is verified structurally (zero gradient of the rate with respect to
  mark parameters).
- Spectral normalization of the transition matrix did nothing.

Use in the paper: one ablation paragraph, "expressiveness belongs in the marks",
which supports the two-valve design. The next run is the one the commit message
names: the `dec-s2p2` mark block on the linear ground.

For "longer period": the levers already tried are windows of 4096 arrivals
(`scripts/seq_len_probe.py` finds the longest trainable window), the 50 s kernel
in the bank, and accumulators carried across windows with a stationary cold
start. The next one is state carried across whole days under the day-level split.

### 4.4 Off-diagonal = interference (note 2)

This has not been taken beyond `note.md`: there is no code, commit or paper text
on bright and dark modes yet. It is worth doing now, because it gives the paper
its explanation and three cheap tests.

- **Reading.** Off-diagonal excitation hybridizes the per-type chains. The
  collective ("bright") mode carries total activity and the Fano curve, through
  the Perron root. Signed combinations ("dark" modes) carry imbalance and mean
  reversion. Pinning the scalar n pins the bright mode; the rate-neutral mark
  head is then free to learn the dark modes. The two-valve design is this
  decomposition.
- **What it explains.** Why towers initialized at the identity under-disperse
  (the likelihood is flat in the bright eigenvalue, so it is never lifted), why
  uniform spectral normalization did nothing, and why the cap produces a negative
  injection response (clipping turns constructive superposition into
  sub-additivity, which is item H).
- **Tests with existing tooling.**
  1. Eigen-spectrum of the typed Kirchner estimate on BTC, ETH and SOL: Perron
     root against the largest diagonal entry, uniformity of the Perron vector,
     count of negative and complex eigenvalues.
  2. Two-event probe on trained models: inject type j at t and type k at t + dt,
     subtract the two single-event responses, plot the remainder against dt.
  3. Project up-move and down-move types onto (1, 1) and (1, −1): a negative dark
     eigenvalue shows mean reversion is carried by cross-excitation.
- **Model step.** T = n·v wᵀ + T_perp, with the Perron part pinned to the
  measured n and only the remainder learned. This keeps the certificate and puts
  the dark modes inside the rate.
- **Wording.** "Interference" only for signed observables and the complex-mode
  state; "collective mode" or "hybridization" for the total rate, since positive
  kernels cannot cancel in total intensity.

Test 1 is a few hours and would fit in the rebuttal window.

## 5. The revised paper

**Claims, old and new.**

| Submitted | Revised |
|---|---|
| S2P2 "drifts or explodes" in closed loop | Uncapped decoders on the S2P2 backbone could not be calibrated on 6 of 9 (factorized) and 3 of 9 (published) checkpoints; no explosion was observed |
| The bounded head makes simulation stable | A ground intensity with a closed-form stability property plus rate-neutral marks can be calibrated and verified; ablations A1–A4 say which component is responsible |
| SS2P2 leads five of twelve stylized facts | Likelihood-trained grounds under-disperse by one to two orders of magnitude; a moment-fitted linear ground closes the Fano gap to within a factor of two with κ ≈ 1 |
| LOB simulation | Crypto LOB simulation, on N assets, two venues, day-level splits |
| (none) | The fitted compensator supports realized-path wash-trading queries |

**Page budget for nine pages of main text.**

| Section | Pages |
|---|---|
| 1 Introduction: the gate (calibratability), the diagnosis (flat likelihood in n), the design | 1.0 |
| 2 Background and related work, with MarS and LOB-Bench positioned | 0.8 |
| 3 Data and events, day-level split | 0.6 |
| 4 Model: rate-neutral marks; capped neural ground; linear ground; what each certifies | 1.6 |
| 5 Protocol: calibration with verification, metrics, price replay | 0.7 |
| 6 Results: prediction (0.5), calibratability with ablations (1.0), dispersion and stylized facts (1.0), price level and MarS-style baseline (0.7) | 3.2 |
| 7 Application: wash-trading queries | 0.7 |
| 8 Limits and conclusion | 0.4 |

Everything else goes to the appendix: propositions and proofs, the calibration
protocol, the Kirchner fit, tower and gate ablations, the interference analysis,
the wash-trading catalogue and listings, per-seed tables, data-quality counters.

## 6. Experiment queue

Ordered by value per unit of effort. "Now" means it needs no new data.

| ID | Experiment | Arms | Needs | When |
|---|---|---|---|---|
| X1 | Cap against real bursts (item H) | analysis | existing data and checkpoints | now, 1 day |
| X2 | A1 S2P2 + TBPTT; A3 SS2P2 without cap | 18 | existing 7-day sets | now, 2–3 days of GPU queue |
| X3 | A2 SS2P2 cold start; A4 readout width | 18 | A4 needs a small code change | after X2 |
| X4 | Eigen-spectrum of the typed Kirchner estimate (4.4, test 1) | analysis | existing data | now, hours |
| X5 | Build events, Coinbase BTC/ETH/SOL, 8–31 Jan | 72 day-tasks | CPU array; raw on disk | start now, runs in background |
| X6 | Benchmark v2 under the day-level split: 7 models + linear ground, 3 assets, 5 seeds | about 120 | X5 | resubmission |
| X7 | Fair-baseline package (item B) | about 40 | X5 for the final numbers | resubmission |
| X8 | Price-level evaluation with sizes (item D) | re-score | X6 checkpoints | resubmission |
| X9 | MarS-style order model on Coinbase (item E) | 2 sizes × 3 assets | X5, port of the module | resubmission |
| X10 | Linear ground: validation-only n*, parametric-marks baselines, `dec-s2p2` marks | about 30 | X5 | resubmission |
| X11 | More assets (XRP, DOGE, BNB) and second venue (Kraken BTC/ETH/XRP) | about 40 | build 93 thin day-tasks; Kraken is built | resubmission |
| X12 | Out-of-time weeks, 15–21 Feb and 15–21 Mar 2026 | re-score | build 42 day-tasks | resubmission |
| X13 | SS2P2 with per-gap quadrature (item I) | 3 | none | P1 |
| X14 | Wash: post-screen days (30 Oct – 9 Nov) on Kraken, with the Coinbase same-asset reference for the same days | 10 + 7 pairs | build 110 + 280 thin day-tasks; fetch controls for those days | with the wash section |
| X15 | Wash: long reference history (Jan – Sep 2026) for the six pairs that have it | 6 pairs | build about 1,640 thin day-tasks on Kraken | optional |

Training is cheap for the S2P2 family with the parallel scan (about 0.06 s per
64 × 1024 step); NHP at 4.35 s per step is the slow arm. Evaluation (streaming
prediction, calibration probes, three roll-out seeds) dominates each arm, and
event construction dominates the calendar.

## 7. Data on the HPC

Project store: `/SAN/medic/TFOW` (5.0 T quota, 874 G used before today). Raw files
live at
`data/{full_order_book,trades}/<venue>/spot/<symbol>/<YYYY-MM>/`, built events at
`data/events/<set>/`.

### 7.1 What was already there

| Venue | Symbols | Raw span | Built events |
|---|---|---|---|
| Coinbase (`cbse`) | btcusdt, ethusdt, solusdt, xrpusdt, dogeusdt, bnbusd | Jan 2026, 31 days each | BTC/ETH/SOL days 1–7 only (`cbse_{btc,eth,sol}_7d`) |
| Coinbase | cfgusd, deepusd, plumeusd, prousd, sxtusd, zamausd, zrxusd | 1–29 Oct 2026 | none (the clean-venue reference for the wash study) |
| Kraken (`krkn`) | btcusd, ethusd, xrpusd, solusd, hypeusd, pepeusd + ten thin pairs | Oct 2026, 9–29 days | all built (`krkn_<pair>_oct`) |
| Binance (`binc`) | btc, eth, sol, xrp, doge, bnb (USDT) | 1 Jul 2025 – 8 Jun 2026 | BTC/ETH/SOL 340/338/343 usable days (`binc_mars`; three day files are empty, see `DATA_COVERAGE.md`), plus MarS-style tokens (`data/tokens/binc_mars`, 309 G) |
| Bitfinex (5 majors), Gemini, Huobi, KuCoin (6 each) | — | Jan 2026, 31 days each | Gemini ETH 7 days (`gmni_eth_7_v2_marks`) |

There are also older 7-day sets from the earlier pipeline (`events/{bfnx,binc,
cbse,gmni,huob,kcon}`, four symbols each, 1–7 Jan). Check their format before
reusing them; the KuCoin ones are under 1 M for a week of BTC.

Every row of the current sets (`cbse_*_7d`, `krkn_*_oct`, `binc_mars`) has
`timestamp`, `events`, `event_count` and `lob_state` with the ten-level ladders
and the recorded mid.

### 7.2 What was downloaded on 11 Nov 2026

Coinbase BTC-USDT, ETH-USDT and SOL-USDT order books and trades for **1 Feb – 31
Mar 2026** (354 files, 13.5 G), into the same tree, by cluster job 7734474 using
`scripts/wash/gcs_fetch.py`. With January this gives one contiguous quarter, 90
days, for the three benchmark assets. The job fetched 168 + 186 files with none
missing, every file passes `gzip -t`, and the store went from 874 G to 887 G
used.

**Wash-suspect tokens (second request, same day).** Everything the provider
holds for 2026 for the ten suspect tokens that was not on the store: Kraken for
all ten and Coinbase for the seven that are listed there. 8,077 files, 19.3 G
(3,641 order-book files and 4,436 trades files), fetched by 22 jobs, one per
venue and month (7734555–7734576), using `code/fetch_wash_suspects.sh`. The
fetched count and the 1,579 files reported missing both match the provider
listing taken beforehand, and no file was corrupt. The store went from 887 G to
905 G used.

Before this fetch every one of these pairs had 1–29 Oct only.

| Venue | Pairs | Order books on the store now | Gaps |
|---|---|---|---|
| Kraken | CFG, FLUX, PLUME, SXT, ZRX | 1 Jan – 9 Nov 2026, 313 days | none; trades on every day |
| Kraken | DEEP | 1 Jan – 9 Nov 2026, 313 days | no trades file on 2 days |
| Kraken | ZAMA, PRO, SPACE | 4 Oct – 9 Nov 2026, 37 days | none in that span |
| Kraken | FUN | 5 Oct – 9 Nov 2026, 36 days | none in that span |
| Coinbase | PRO, SXT, ZRX | 1 Jan – 9 Nov 2026, 313 days | none |
| Coinbase | CFG, PLUME | 1 Jan – 9 Nov 2026, 313 days | no trades file on 2 days each |
| Coinbase | DEEP | 11 Feb – 9 Nov 2026, 268 days | order book absent 20–23 Jun |
| Coinbase | ZAMA | 2 Feb – 9 Nov 2026, 263 days | order book absent 20 Jun – 7 Jul; no trades file on 31 days |

Limits that come from the provider, not from the fetch:

- Kraken order books for FUN, ZAMA, PRO and SPACE begin on 4–5 Oct 2026. Their
  2026 trades were fetched as well (195 to 228 earlier days each), but a day
  with trades and no order book cannot be built into typed events.
- FUN, FLUX and SPACE are not listed on Coinbase, so they have no clean-venue
  reference.
- The gaps in the table are absent at the provider. Several fall around 20–23
  June 2026 on both venues, which looks like a feed outage.
- 9 Nov 2026 was the latest day in the bucket on 11 Nov.
- For CFG and ZRX the provider goes back to Aug 2024 on Kraken, and for PRO and
  ZRX on Coinbase; only 2026 was fetched.

The control pairs were not extended. Kraken BTC still covers 16–29 Oct and ETH
and XRP cover 1–9 and 16–29 Oct, so a detector run on the new suspect days has no
controls for the same days until those are fetched too. The provider has them:
eleven days each for 30 Oct – 9 Nov, 4.2 G in all (`DATA_COVERAGE.md`,
Section 7, gives the command).

No equity data were downloaded. A Nasdaq ITCH fetch was started before the
decision and was cancelled; its partial file and directory were removed from the
store.

The provider bucket holds these pairs from Aug 2024 to the present, so any other
span is one command. `qsub -v` splits on commas, so lists are written with `+`:

```bash
cd /SAN/medic/TFOW/reviewer_data
qsub -o logs/ -l h='!hoots*' -v SPEC=2026-04:1-30+2026-05:1-31,PAIRS=btcusdt+ethusdt+solusdt code/fetch_cbse_extend.sh
```

### 7.3 Build queue for the new days

Event construction is the expensive step (hours per dense day; the worker allows
36 h). Submit from a directory on the SAN and send logs there, because the home
directory is at quota (7.5):

```bash
mkdir -p /SAN/medic/TFOW/logs/build && cd /SAN/medic/TFOW/logs/build
for c in btc:btcusdt eth:ethusdt sol:solusdt; do
  coin=${c%%:*}; sym=${c##*:}
  qsub -N ev_${coin}_jan -t 8-31 -o /SAN/medic/TFOW/logs/build/ \
       -v VENUE=cbse,SYMBOL=$sym,OUTSET=cbse_${coin}_q1,MONTH=2026-01,REPO=$HOME/simulation \
       $HOME/simulation/scripts/build_events_day.sh
done
# Out-of-time weeks: -t 15-21 with MONTH=2026-02, then with MONTH=2026-03
```

`cbse_<coin>_q1` is a new set name; link the seven existing day files from
`cbse_<coin>_7d` into it so that days 1–7 are not rebuilt. Run one day as a smoke
test (`-t 8`) before the full array.

For the suspect tokens, the days after the screen are the cheapest useful build
(thin books, `tmem=8G` as in `scripts/wash/build_events_pairs.sh`):

```bash
cd /SAN/medic/TFOW/logs/build
for p in funusd fluxusd zamausd sxtusd deepusd prousd spaceusd cfgusd plumeusd zrxusd; do
  qsub -N ev_$p -l tmem=8G -o /SAN/medic/TFOW/logs/build/ -t 30-31 \
       -v VENUE=krkn,SYMBOL=$p,OUTSET=krkn_${p}_oct,MONTH=2026-10,REPO=$HOME/simulation \
       $HOME/simulation/scripts/build_events_day.sh
  qsub -N ev_$p -l tmem=8G -o /SAN/medic/TFOW/logs/build/ -t 1-9 \
       -v VENUE=krkn,SYMBOL=$p,OUTSET=krkn_${p}_nov,MONTH=2026-11,REPO=$HOME/simulation \
       $HOME/simulation/scripts/build_events_day.sh
done
```

The worker stops with `TRADES_MISSING` when a day has an order book and no trades
file, which happens on some days of the thin pairs (Section 7.4). Decide whether
such a day is skipped or built with an empty trade set before running the long
history.

### 7.4 Audit of `/SAN/medic/TFOW/data`

Run after each download. The full report is `iclr_review/DATA_AUDIT.md`, copied
from `/SAN/medic/TFOW/reviewer_data/`: coverage per venue and symbol, built event
sets, raw days with no events yet, and integrity. `iclr_review/DATA_COVERAGE.md`
is the readable summary: month-by-month tables, exact gap dates, the comparison
with what the provider holds, and the checks made after this audit. State after
both downloads:

- **Size.** 190.2 G of order books in 7,337 files and 24.2 G of trades in 8,145
  files. No stray, partial or zero-byte files in the raw trees.
- **Integrity.** All 9,950 Coinbase and Kraken raw files pass `gzip -t` (job
  7734577: 4,571 order-book and 5,379 trades files, none invalid). That covers
  the benchmark majors, the extra assets, the suspect tokens and the controls.
  Each file fetched on 11 Nov had also been read through as gzip by the fetcher
  before it was moved into place. The other venues were not decompressed, but
  every raw file on the store (15,482 files, all seven venues) has exactly the
  size of the provider's object.
- **Coinbase BTC, ETH, SOL.** 90 consecutive days each, 1 Jan – 31 Mar 2026,
  with a trades file for every order-book day and no gaps.
- **Suspect tokens.** As in the table of Section 7.2.
- **Binance.** The order book is missing for BTC on 17 Mar 2026 and for ETH on
  21–24 Mar 2026. Those files are absent at the provider (the trades files exist
  there), so the days cannot be built.
- **Kraken controls.** ETH and XRP have no 10–15 Oct, which is how the two fetch
  passes were specified (days 1–9, then 16–29).

Days with raw data and no built events, for the sets the plan uses:

| Set | To build |
|---|---|
| Coinbase BTC, ETH, SOL | 83 days each: 8 Jan – 31 Mar (24 + 28 + 31) |
| Coinbase XRP, DOGE, BNB | 31 days each (XRP has days 1–7 only in the old format) |
| Kraken CFG, FLUX, PLUME, SXT, ZRX, DEEP | 284 days each: 1 Jan – 30 Sep and 30 Oct – 9 Nov (DEEP: 282 with trades) |
| Kraken FUN, ZAMA, PRO, SPACE | 11 days each: 30 Oct – 9 Nov |
| Coinbase CFG, PLUME, PRO, SXT, ZRX | all 313 days (CFG, PLUME: 311 with trades) |
| Coinbase DEEP, ZAMA | 268 and 232 days with both files |
| Kraken controls, Binance SOL | none, fully built |
| Binance BTC, ETH | rebuild three empty days: 5–6 Feb 2026 (BTC), 5 Feb 2026 (ETH) |

To rerun the audit after the next fetch or build:

```bash
cd /SAN/medic/TFOW/reviewer_data && qsub -o logs/ -l h='!hoots*' code/audit_tfow_data.sh
```

### 7.5 Blocker: the cluster home directory is at quota

Writes to `/home/honglifu` fail with "Disk quota exceeded" (tested 11 Nov; the
new job scripts could not be copied into `~/simulation`). Until space is freed:

- nothing can be deployed to `~/simulation`, and jobs that write logs or
  `experiments/` under home will fail;
- today's scripts and logs are on the SAN instead
  (`/SAN/medic/TFOW/reviewer_data/{code,logs}`), with copies in this repo under
  `scripts/reviewer_data/`.

Usage on 11 Nov (job 7734476, `logs/home_du.o7734476`): 51 G in total against the
50 G quota.

| Directory | Size |
|---|---|
| `~/simulation` (mostly `experiments/`) | 35 G |
| `~/volume-set-mtpp` | 8.7 G |
| `~/.cache` | 6.3 G |
| everything else | under 0.3 G |

Two ways out, both yours to choose: clear `~/.cache` (package and model caches,
normally safe to regenerate), or move `~/simulation/experiments` to the SAN and
leave a symlink, as `scripts/wash/move_to_san.sh` did for the wash runs. Nothing
was deleted or moved in home today.

## 8. What to post before 18 Nov

A short, factual reply to each reviewer, with no promises beyond what is run.

**To iGDJ.** Accept the framing: closed-form against weight-dependent bound,
κ-sensitivity and not explosion. Report the Gemini 2×2 as preliminary evidence
that TBPTT is not the source, and A1 and A3 if they finish. Answer Q2 with the
numbers from X1. Answer Q3 with the three facts in item I. Answer Q4 with the two
definitions and the corrected sentence.

**To qLsX.** Agree that the split is wrong and say in your own words why it was
done (my guess: with seven days, each split was meant to see every day). State
the day-level protocol and that the
data for it are on disk: 31 days for six assets, 90 days for three. On fairness,
state exactly what differs between `S2P2_pub` and the published recipe, and list
the fairness package as the plan. Do not claim results that are not in hand.

**To u8C3.** MarS: the released checkpoints are small models from a paper that
trains on Chinese equity orders, and the repository describes no training code,
so the comparison has to be a reimplementation trained on our data; say it is
under way. Price: post the
existing replay table with its proxy caveat and describe the recorded-mid
protocol. Stocks: the claim is narrowed to crypto.

If a revised PDF is uploaded, limit it to text: the reframed abstract and
introduction, the corrected counts, the limitation paragraph, and the new
evidence in the appendix. Check the page limit for revisions in the Author Guide
first.

## 9. Open decisions

1. Reply and stay in, or withdraw. A reply costs about a day and iGDJ's follow-up
   would be useful. Check the venue's policy on withdrawn submissions before
   choosing.
2. One paper or two: wash trading as a 0.7-page application here, or moved to the
   companion detection paper (4.2).
3. The name and title once the linear ground is the headline simulator (4.1).
4. USDT or USD pairs on Coinbase. The benchmark uses the USDT books; the USD
   books are the venue's primary markets and are in the same bucket.
5. Target venue and date for the resubmission, which sets how much of Section 6
   is in scope.

## 10. Carried over from the draft (`AUTHOR ACTION REQUIRED` comments)

- Sampler provenance: the ETH and SOL SS2P2 roll-outs finished before thinning
  became the default, while the text says all SS2P2 roll-outs used thinning.
  Re-roll with `--fixed-k --sampler thinning` or state the mix.
- The 200-proposal force-accept is not logged; it caps gaps at 1.2–3.0 s.
- Confirm from the cluster logs that the BTC re-runs trained with the scan.
- The appendix says BTC-USD, ETH-USD, SOL-USD; the files are the USDT pairs.
- A simultaneous feed gap on 6 Jan 2026, 21:40–22:02 UTC, falls in the old test
  split.
- Dataset documentation: per-split counts, timestamp resolution, data-quality
  counters (emptied levels, same-timestamp rows, merged prints, untyped and
  multi-type arrivals; the numbers are in the comment in `method.tex`).
- Per-seed tables for Tables 1 and 2.
- Speed-benchmark raw logs; confirm the PCT-LSTM timing row.
- The per-asset manipulation reading in the appendix has no measurement behind
  it. The wash detector can now supply one.
