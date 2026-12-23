# Cross-check report: SS2P2 interference channel vs the photon-counting picture

- **Brief:** `physics_spec/crosscheck_brief.md`, saved verbatim next to this file. The IDs below (B1 to B7, N1 to N7, S1 to S14, pitfalls 1 to 10, T1 to T12) are defined there.
- **Dates:** the checks were first run on 19 November 2026 and re-run on 25 November 2026.
- **Code state:** the working tree on 25 November 2026, branch `per-type-s2p2-towers`, last commit `5cd534e` plus uncommitted changes. The channel itself (`volume_set_mtpp/models/ss2p2i_decoder.py`) is not yet committed. All line numbers refer to this tree.
- **Scope:** the check was report only, and it changed no code. The files it added are this report, the brief, and the two test scripts in `physics_spec/`.
- **Change after the check:** later on 25 November, at the author's request, the training defaults for `--decoder-type ss2p2i` were changed to match the brief (section 9). That edit touched `volume_set_mtpp/training/train.py` and `tests/test_ss2p2i.py` only. The report describes the tree after it, and says what the code did before wherever the two differ.

## Verdict

The code implements the brief's centered variant (`--intf-mode full`). The twin (`self`) and an `off` mode can be selected on the same checkpoint, because both states `Z` and `D` are always tracked. No item FAILS, T1 to T12 all pass, and the repo's own tests in `tests/test_ss2p2i.py` pass (11 at the time of the check, 12 with the one added in section 9). The disagreements are in defaults and in bookkeeping around the channel; they are ranked in section 4. Three of the five default differences found by the check have since been removed (section 9).

## What changed between the two runs

Five of the cited files were edited between 19 and 25 November (the 68-type vocabulary on 20 November, the book-rule event constructor on 25 November). Three consequences for this report:

- **Vocabulary.** The loader's default vocabulary is now 68 types: the brief's 62 plus one out-of-top-10 type per class (LO, CO, IS) and side. The 62-type vocabulary is selected with `--event-schema 62` or `BFNX_EVENT_SCHEMA=62` (`training/data_loader.py:30-51`, `training/train.py:369-372`). The channel accepts either size (`models/ss2p2i_decoder.py:131-140`). At 68 types, 24 rows of the amplitude table carry a sign (the 22 of the brief plus `IS_b_OUT` at +1 and `IS_a_OUT` at -1).
- **Numbers.** At 62 types, every figure from T1 to T12 came out the same on 25 November as on 19 November, to the last printed digit. The seeds are fixed, so this shows that the edits of 20 and 25 November did not change the behaviour of the channel, the loss or the sampler on these tests.
- **68 types.** T5 to T9 were also run at 68 types and pass (section 3).

## 1. Status table

Paths are under `volume_set_mtpp/` (`models/`, `training/`, `evaluation/`, `process/`) unless they start with `scripts/`. `K` is the number of types, 62 or 68.

| ID | Status | Where | Note |
|---|---|---|---|
| B1 | PASS at 62 types; DIFFERS in layout and in the default vocabulary | `ss2p2i_decoder.py:131-144,204,207`; `volume_set_mtpp.py:734`; `train.py:761-762` | The table is stored `[K, R]`, one row per type (the brief writes `[R, 62]`). It is indexed by the same argmax as the mark target, and `p @ A` runs over the mark head's `K` outputs. `K` is 68 unless 62 is requested (4.1). |
| B2 | PASS | `ss2p2i_decoder.py:236-239,283` | `Z` changes only by decay and by `+ J`. The only clamps are on elapsed time (225) and on the decay exponent (282). |
| B3 | PASS | `ss2p2i_decoder.py:171` | `q = (Z * Z).sum(-1)`. |
| B4 | PASS | T3 | The cross term is negative in T3. |
| B5 | PASS | `ss2p2i_decoder.py:236-241,268` | Left states exclude the event's own jump (T5). |
| B6 | PASS | `ss2p2i_decoder.py:182-187`; `volume_set_mtpp.py:279-280` | One rate function, always capped. See 4.5 for a float32 caveat of one rounding step. |
| B7 | PASS | `ss2p2i_decoder.py:172-173,237,239` | Twin as in S14. |
| N1 | PASS (absent) | `ss2p2i_decoder.py`, whole file | No normalization of `Z`. |
| N2 | PASS (absent) | `ss2p2i_decoder.py:226-228` | Real, elementwise decay only. No matrix acts on `Z`. |
| N3 | PASS (absent) | `ss2p2i_decoder.py:238` | Additive jump. |
| N4 | PASS (absent) | `ss2p2i_decoder.py:125`; `volume_set_mtpp.py:480-513` | `omega` is a fixed buffer. The compensator is a numerical integral. |
| N5 | PASS (absent) | `ss2p2i_decoder.py:189-190` | The mark head reads the backbone columns only. |
| N6 | PASS (absent) | `ss2p2i_decoder.py:266-270` | The backbone runs without `Z`. `q` is one additive input to the rate head. |
| N7 | PASS (present) | `ss2p2i_decoder.py:205-208` | Jumps are centered. |
| S1 | PASS | `ss2p2i_decoder.py:205-207` | `p` is computed under `no_grad` from the left-limit state. |
| S2 | PASS | `ss2p2i_decoder.py:203,208` | Untyped arrivals get `J = 0`. |
| S3 | PASS | `ss2p2i_decoder.py:236,238,283` | |
| S4 | PASS | `ss2p2i_decoder.py:171,283,300-304` | `Z` is decayed by `exp(-omega u)`, then squared. |
| S5 | PASS | `ss2p2i_decoder.py:176-180` | |
| S6 | PASS | `ss2p2i_decoder.py:184-187`; `ss2p2_decoder.py:122-130` | |
| S7 | PASS | `ss2p2i_decoder.py:268`; `volume_set_mtpp.py:584-589` | |
| S8 | PASS, by default since the change of section 9; before it, PASS with flags and DIFFERS by default | `volume_set_mtpp.py:617-620,634-648`; `train.py:324-348,505-508,520-524` | The quadrature is Gauss-Legendre on log-spaced nodes plus a rectangle for the first sliver. At the time of the check the CLI defaults were the endpoint rule and a `log lambda` sum over typed arrivals only (4.1 and section 5). |
| S9 | PASS | T6 | Exact zeros in both directions. |
| S10 | PASS | `volume_set_mtpp.py:563`; `train.py:157,166-171,209-211` | `[Z, D]` is carried detached and set to zero at lane starts. |
| S11 | PASS | `ss2p2i_decoder.py:49-76,144`; `train.py:759-772` | `A = s_e * alpha_r`. `m` and `rho` are measured on the train split. The side of a market order is the side it hit (`process/event_construction_chunked.py:342-351`, and `880-904` under the book rules). |
| S12 | PASS with `thinning-exact`; DIFFERS by default | `stylized_facts.py:452,484-515,993` | The default sampler is `inversion` (4.1). |
| S13 | PASS | `world_model_diagnostics.py:138-143`; `stylized_facts.py:452` | `kappa` scales the rate and the ceiling only. |
| S14 | PASS | `ss2p2i_decoder.py:173,237,239` | |
| Pitfall 1 | PASS | `ss2p2i_decoder.py:160-165,177-180` | `[u, Z, D]` share one tensor for transport only. The gate, the tanh and the mark head read `u`. |
| Pitfall 2 | PASS | `ss2p2i_decoder.py:180,186` | `q` is added before the cap. |
| Pitfall 3 | PASS | T1, T5 | |
| Pitfall 4 | PASS | `ss2p2i_decoder.py:227-228,283` | |
| Pitfall 5 | PASS | `ss2p2i_decoder.py:205-207` | Left limit, no gradient, `K` outputs with no padding index. |
| Pitfall 6 | PASS | T9 | The twin increment equals `J^2`, and differs from `a_e^2` by up to 5.2e-3. |
| Pitfall 7 | PASS | T11 | |
| Pitfall 8 | PASS | `ss2p2i_decoder.py:144` | 22 signed rows are non-zero (24 at 68 types). The 40 limit and cancel rows (44 at 68 types) start at zero as S11 says, and still receive gradient (1.4e-1). |
| Pitfall 9 | PASS | `train.py:209-211` | |
| Pitfall 10 | PASS | `ss2p2i_decoder.py:208` | |

### Values the code uses

- **Types:** 68 by default, 62 on request (`data_loader.py:22-23,47`).
- **Channel:** `R = 3`, memories 2 / 20 / 200 s held fixed, `q0 = 0.06` (`train.py:501-504`; `ss2p2i_decoder.py:99-100`).
- **Cap:** `z_max = 14` in the decoder (`ss2p2i_decoder.py:96`; `volume_set_mtpp.py:1022`), in the run script (`scripts/ss2p2i_cbse.sh:71`) and, since the change of section 9, as the `train.py` default for `ss2p2i` (`train.py:324,557-560`). At the time of the check the `train.py` default was 6.0 for every decoder; it is still 6.0 for the others.
- **Quadrature:** `Q = 8` over 3 decades in training, 32 over 5 decades in eval mode (`train.py:509-512`; `volume_set_mtpp.py:1248-1251`).
- **Scale:** `sigma` is learned, initialised at `m / ln 2` (`ss2p2_decoder.py:92-93`).
- **Width:** hidden size 64 in the run script (`scripts/ss2p2i_cbse.sh:75`).

## 2. T1 to T4

**T1.** The values obtained are below. Every entry equals the brief's expected table in all printed digits, so the expected table is not repeated. The largest deviation is 4.8e-7 on states and 4.4e-5 on rates (tolerances 1e-5 and 1e-3).

| t | read | Z | q | D | rate from q | rate from D |
|---|---|---|---|---|---|---|
| 0.0 | before | 0.000000 | 0.000000 | 0.000000 | 40.0000 | 40.0000 |
| 0.0 | after | 0.500000 | 0.250000 | 0.250000 | 47.6631 | 47.6631 |
| 0.5 | before | 0.389400 | 0.151633 | 0.151633 | 44.5409 | 44.5409 |
| 0.5 | after | 0.889400 | 0.791033 | 0.401633 | 67.2250 | 52.7445 |
| 1.0 | before | 0.692666 | 0.479786 | 0.243603 | 55.4885 | 47.4559 |
| 1.0 | after | 1.192666 | 1.422452 | 0.493603 | 94.5522 | 55.9823 |
| 1.5 | before | 0.928849 | 0.862760 | 0.299385 | 70.1046 | 49.2825 |
| 1.5 | after | 0.428849 | 0.183911 | 0.549385 | 45.5502 | 58.0022 |
| 3.5 | no event | 0.157765 | 0.024890 | 0.074351 | 40.7226 | 42.1852 |

| Quantity | Obtained | Expected |
|---|---|---|
| Sum of the four `log lambda` terms in `compute_loss` | 15.751449 | 15.751452 from the "before" rates (the "after" rates would give 16.440170) |
| `log lambda` at the target time 3.5 | 3.706783 | 3.706783, which is log(40.7226) |
| Mark log-likelihood of the four events | -2.772589 | -2.772589, which is 4 log(1/2) |
| Integral of `lambda` over [0, 3.5], 32 nodes (eval mode) | 178.590912 | 178.590924 (adaptive reference) |
| Integral of `lambda` over [0, 3.5], 8 nodes (training) | 178.590885 | 178.590924 (adaptive reference) |

**T2.**

| Quantity | Obtained | Expected |
|---|---|---|
| `abar` | [0.016, 0.014] | [0.016, 0.014] |
| `J(e=0)` | [0.064, 0.016] | [0.064, 0.016] |
| `J(e=1)` | [-0.096, 0.016] | [-0.096, 0.016] |
| `J(e=2)` | [-0.016, -0.064] | [-0.016, -0.064] |
| `sum_e p_e J(e)` | [6e-18, -2e-18] | [0, 0] |

**T3.**

| Quantity | Obtained | Expected |
|---|---|---|
| `q - D` just after the sell, from the code | -0.365474 | -0.365474 |
| Brute-force sum over pairs of past events | -0.365474 | -0.365474 |

**T4.**

| Quantity | Obtained | Expected |
|---|---|---|
| Ceiling `lambda_bar` from `rate_bounds()` | 807.9093 | 807.9093 |
| Ceiling over neutral rate | 20.1977 | 20.1977 |
| Rate at `z_raw` = 1e6, 1e30, 1e60 and inf, double precision, both modes | 807.909271 | finite and at most 807.9093 |
| Rate at `z_raw` = 1e6, 1e30 and inf, float32, both modes | 807.909302 | finite and at most 807.9093 |

No NaN and no inf appeared. In float32 the saturated rate is 2.1e-5 above the value `rate_bounds()` returns, and 1.8e-6 above the rounded figure 807.9093 (see 4.5). The value 1e60 cannot be stored in float32, so that case was run in double precision only.

## 3. T5 to T12

The table reports the 62-type vocabulary. T5 to T9 use random-weight models with amplitudes on every type and a live backbone term. T10 to T12 use a random-weight 62-type model with `z_max = 14`, amplitudes doubled, and a buy bias in the mark head so that `abar` is not zero.

| Test | Result | Measured |
|---|---|---|
| T5 | PASS | Changing event i (to MO_b, LO_b_L1 or untyped; scan and loop paths) leaves `lambda`, `p`, `abar` and `[u, Z, D]` at events up to i with difference exactly 0. At event i+1, `lambda` moves by 6 to 16 ev/s. |
| T6 | PASS | Timing terms only: the gradient is exactly 0 on all four mark-head tensors (quadrature and endpoint, both modes); it is 2.9 on the amplitudes, 25 on `w` and 12 on the backbone. Mark term only: exactly 0 on the amplitudes and on `w`. |
| T7 | PASS | With `A = 0`: `q = 0` and the largest `dq/dA` is 0 in both modes. |
| T8 | PASS | Flipping channel 1 for all types changes the rates at and between events by exactly 0. The loss is identical to 10 decimals. `Z_1` flips sign (largest value 0.67). |
| T9 | PASS | The largest difference between `D` and the brute-force self term is 1.4e-16, over 60 left limits and three later times. |
| T10 | PASS | Mode `full`: accepted share 0.063461 against rate/ceiling 0.063537 (246,393 arrivals; difference -0.12%, about 0.6 standard errors). Mode `self`: 0.054010 against 0.054019 (209,483 arrivals). The largest rate/ceiling seen was 1.000000 in mode `full` and 0.081 in mode `self`. |
| T11 | PASS | `lam_star` is 565.5365, equal to 0.7 × 807.9093. The rate ratio is 0.7000000. The differences in `p`, `abar`, `J`, the state, `A` and `omega` are exactly 0. Accepted share is 0.048154 against 0.048139. |
| T12 | PASS (first half); second half run in part | 2,048 paths at t = 20 s: mean `q - D` is -0.0010 with standard error 0.0164, against a mean `q` of 0.400. Per channel: -0.0107 ± 0.0084, +0.0086 ± 0.0100, +0.0011 ± 0.0020. Details in section 6. |

**68 types.** T5 to T9 at 68 types (25 November): T5 differences exactly 0 at events up to i, and 2.4 to 30 ev/s at event i+1; T6 exactly 0 on the mark head from the timing terms, 8.0 on the amplitudes; T7 zero; T8 exact invariance; T9 largest difference 1.1e-16, with the twin increment differing from `a_e^2` by up to 8.2e-3. T10 to T12 were not run at 68 types.

## 4. Disagreements, ranked by effect on output

1. **The defaults do not give the brief's model.** At the time of the check, a run started with `--decoder-type ss2p2i` and no other flag differed from the brief in five ways. The first three were removed after the check (section 9); the last two remain.
   - Removed: `--compensator` defaulted to `endpoint`. On my test model that rule is 8.7% low in total (section 5). The default for `ss2p2i` is now `quadrature` (`train.py:505-508`).
   - Removed: `--ss2p2-wnorm-cap` defaulted to 6.0, which overrode the decoder's 14. The default for `ss2p2i` is now 14.0 (`train.py:557-560`).
   - Removed: `--count-untyped` was off, so `log lambda` was summed at typed arrivals only. It is now on by default for `ss2p2i` (`train.py:520-524`).
   - Remains: `stylized_facts.py --sampler` and `--calibrate-sampler` default to `inversion` (`stylized_facts.py:993,998`).
   - Remains: `--event-schema` resolves to 68 types (`train.py:369-372`; `data_loader.py:47`). This default is new since 20 November.

   The run script sets the first four explicitly (`scripts/ss2p2i_cbse.sh:71,83,90,92`), so the runs submitted on 18 and 19 November match the brief on those. The script does not name the vocabulary, because it predates the option. Those runs predate the 68-type vocabulary as well, so they used 62 types; the same script run today would resolve to 68 unless `BFNX_EVENT_SCHEMA=62` is exported.
2. **The reported test metrics use a different integral.** `genuine_eval.py:130-166` computes the time NLL, the mean compensator mass and the KS statistic with a trapezoid on a 32-point log grid from 1e-4 to 60 s (`scripts/ss2p2i_cbse.sh:141-143` passes `--dt-grid-points 32`). The 32-node per-gap rule is used only in the eval-mode loss. On a random-weight model with fast transients the grid rule is 0.35% low in total, 0.5% off at the median gap and 11% off at the worst gap. That is indicative only; it was not measured on a trained checkpoint.
3. **A record with several types jumps by one type only.** The jump uses the first active type in vocabulary order (`ss2p2i_decoder.py:204`), the same one the mark likelihood scores (`volume_set_mtpp.py:734`). Limit and cancel types come first in the vocabulary (`data_loader.py:85-119`), so a record holding both a limit order and a market order jumps as a limit order, which has amplitude zero at initialisation. The brief assumes one type per arrival. How common such records are was not measured.
4. **One arrival per window is counted twice in the loss.** Each window's target is the next window's first input (`data_loader.py:631-645` and `1206-1226`). The carried state is correct, but `log lambda`, `log p` and the gap integral of 1 arrival in 1,024 enter the loss twice.
5. **The float32 ceiling is exceeded by one rounding step.** At saturation the float32 rate is 2.1e-5 ev/s (2.6e-8 relative) above `rate_bounds()` (`ss2p2_decoder.py:128-130`). The sampler tolerates it: its guard is at 1 + 1e-4 (`stylized_facts.py:529-531`).
6. **The legacy `--sampler thinning` is not exact.** It clamps the acceptance ratio and accepts the 200th proposal unconditionally (`stylized_facts.py:380,385-386`). It can be selected, but the run script does not use it.
7. **Gradient clipping is global** (`train.py:193`). Timing gradients never reach the mark head, but they do change the clip factor applied to its update.
8. **Negligible.**
   - The code takes `log(lambda + 1e-8)` (`volume_set_mtpp.py:618,620,663`).
   - Gaps are clamped at `max_dt` (1e4 s) in the event scan but not on the query path (`ss2p2i_decoder.py:225,297`).
   - `Z` is stored in float32 between windows.

## 5. Notes on S8: the compensator

S8 asks for `sum_i [log lambda(t_i) + log p(e_i | t_i)] - integral of lambda`, with the integral computed by a Q-node rule in every gap and `q` exact at each node. The code computes this when the compensator is `quadrature` and untyped arrivals are counted. Since the change of section 9 both are the defaults for `--decoder-type ss2p2i`. At the time of the check both had to be passed as flags (`--compensator quadrature`, `--count-untyped`).

**The quadrature rule.** `compute_loss` integrates each gap separately (`volume_set_mtpp.py:634-648`; the rule is `gap_compensators`, `480-513`):

```
u_k = gap * exp(x_k),   x_k = Gauss-Legendre nodes on [-d ln 10, 0]
integral ≈ gap * [ 10^-d * lambda(u_1)  +  sum_k w_k * (u_k / gap) * lambda(u_k) ]
```

- **Node placement.** The nodes are evenly spaced in log time over the last `d` decades of the gap, so most of them sit just after the previous arrival, where the rate changes fastest.
- **First sliver.** The piece from 0 to `gap * 10^-d` is outside the nodes and is charged as a rectangle at the first node.
- **Settings.** 8 nodes over 3 decades in training, 32 nodes over 5 decades whenever the model is in eval mode. The node counts are CLI flags; the decades are config keys only (`volume_set_mtpp.py:1250-1251`).
- **Exactness at nodes.** Each node's state comes from `hidden_from_right` (`ss2p2i_decoder.py:300-304`), which relaxes the backbone and decays `Z` and `D` in closed form, so `q` is exact at every node.
- **Gap starts.** Gap i starts from the state after event i-1, and the first gap from the carried state. A gap of length zero contributes exactly 0.

The brief says only "Q-node quadrature", so the log-spaced rule is a choice the brief leaves open.

**The endpoint rule.** With `--compensator endpoint` the integral of each gap becomes `lambda(t_i-) * dt_i` (`volume_set_mtpp.py:658`), one rate value taken at the end of the gap. After an arrival the rate usually relaxes downward, so the end of the gap is where it is lowest, and the rule charges too little. With `--no-count-untyped`, `log lambda` is summed at typed arrivals only (`volume_set_mtpp.py:617-620`) while the integral still covers every gap. Both remain the defaults for every decoder other than `ss2p2i`. Before the change of section 9 they were the defaults for `ss2p2i` as well, so a bare `--decoder-type ss2p2i` run trained on

```
sum over typed arrivals of log lambda  -  sum_i lambda(t_i-) * dt_i
```

**Measured accuracy.** Error of each rule against a 256-node reference, on a random-weight model with fast transients (2 streams of 64 gaps):

| Rule | Total, 62 types | Median gap, 62 types | Worst gap, 62 types | Total, 68 types | Worst gap, 68 types |
|---|---|---|---|---|---|
| Per-gap quadrature, 8 nodes (training) | -2.6e-6 | 2.3e-8 | 2.4e-5 | +2.0e-7 | 6.2e-5 |
| Per-gap quadrature, 32 nodes (eval-mode loss) | -2.8e-11 | 1.3e-12 | 3.9e-10 | -2.9e-11 | 3.9e-10 |
| `genuine_eval` grid rule, 32 points | -0.35% | 0.53% | 11% | -0.27% | 11% |
| Endpoint rule (CLI default) | -8.7% | 0.94% | 25% | -5.5% | 25% |

The repo's own accuracy test (`tests/test_ss2p2i.py:165-187`) prints the endpoint rule 7.5% low in total in mode `full` and 6.6% low in mode `self`.

## 6. Notes on T12: mean-neutral interference

**Why the quantity should be zero.** `q - D` is the cross-term part of `q`: a sum over pairs of past events of `J_i * J_j` times a decay weight. Each jump is `A[:, e_i] - abar(t_i)`, and `abar` is the mean of `A[:, e]` under the same `p` the mark is drawn from. Given everything before `t_i`, the jump therefore has mean zero, and every pair product averages to zero. This holds at any fixed time even though `q` feeds back into the rate, because the arrival time is fixed before the mark is drawn.

**How it was run.** The model is the repo's decoder with random weights, 62 types, `z_max = 14` and memories 2 / 20 / 200 s. The amplitudes were doubled and a buy bias was added to the mark head, so that `abar` is clearly non-zero and the centering has work to do. The repo's exact thinning sampler generated 2,048 paths of 20 s from a cold state (about 906 arrivals per path at 45.3 ev/s). Each simulated stream was then replayed through the decoder, and `Z` and `D` were read at t = 20 s.

| Channel | mean Z² | mean D | mean (Z² - D) | Standard error | In standard errors |
|---|---|---|---|---|---|
| 2 s | 0.18824 | 0.19893 | -0.01069 | 0.00836 | -1.3 |
| 20 s | 0.17615 | 0.16756 | +0.00859 | 0.00998 | +0.9 |
| 200 s | 0.03553 | 0.03445 | +0.00108 | 0.00197 | +0.5 |
| Total | 0.39992 | 0.40094 | -0.00101 | 0.01636 | -0.06 |

Two side checks agree. The mean of `Z` is zero in every channel (-0.0035 ± 0.0096, +0.0011 ± 0.0093, +0.0002 ± 0.0042). The sampler's own time-averaged cross/self ratio over the whole 20 s is +0.003, -0.008 and -0.018 per channel.

**Strength of the evidence.** The standard error is 4.1% of mean `q`. The brief's reference run had 0.0012 on a mean `q` of 0.49, which is 0.24%, from about 200 times as many paths. This run would detect a cross term above roughly 12% of `q` (three standard errors) and would miss a bias of a few percent. The 200 s channel had not warmed up: 20 s into a 200 s memory gives about 18% of the stationary level. The property holds at any fixed time, so the test is valid, but the slow channel was not tested at its stationary size.

**Second half.** The brief's contrast is centering off with trend-following marks. The code has no switch for centering, so the jump function was replaced inside the test script with the uncentered `A[:, e]`. The marks still came from the model's own biased `p`; trend-following marks would need a trained or hand-built mark head, since the head reads only the backbone state. Over 128 paths of 10 s, mean `q - D` was +221 ± 15, mean `q` was 225, and the rate averaged 319 ev/s against a ceiling of 808. This shows the mechanism the brief describes, with jumps of non-zero mean accumulating and pushing the rate toward the ceiling, through a constant buy bias and without trend following.

**What T12 leaves open.** It tests the model's own samples. On real data the marks are not drawn from `p`. A probe of 18 November on ETH (`scripts/ss2p2i_channel_probe.py`, teacher forcing, not re-run for this report) found cross terms of 1.2, 7.7 and 44 times the self terms for the 2, 20 and 200 s memories. A T12 pass says that the code centers correctly. It gives no evidence on whether the cross terms vanish on data.

## 7. Limits of this check

- All numeric tests use small or random-weight models. No trained checkpoint was loaded.
- The share of records that carry several types (4.3) was not measured.
- The error of the `genuine_eval` grid rule (4.2) was measured on a random-weight model only.
- T12 was run at 2,048 paths, against 400,000 in the brief's reference run, and its second half used a constant buy bias in place of trend-following marks.
- T10 to T12 were run at 62 types only.

## 8. Reproducing the numbers

Both scripts read the repo and write nothing. Run them from the repo root.

```
PYTHONPATH=. python3 physics_spec/brief_checks.py              # T1 to T9 and the compensator comparison, under a minute
PYTHONPATH=. python3 physics_spec/brief_sampler_checks.py      # T10 to T12, about 10 minutes on a laptop CPU
PYTHONPATH=. python3 -m pytest tests/test_ss2p2i.py -q         # the repo's own tests (12 after section 9)
```

Both scripts use the 62-type vocabulary of the brief. Setting `BRIEF_EVENT_TYPES=68` runs them on the 68-type vocabulary. Seeds are fixed, so the 62-type figures above reproduce digit for digit on the same machine.

## 9. Change made after the check: training defaults for `ss2p2i`

The check found that a run started with `--decoder-type ss2p2i` and no other flag trained on the endpoint rule, summed `log lambda` over typed arrivals only, and used `z_max = 6` (4.1). On 25 November, at the author's request, the defaults were changed so that such a run gives the brief's likelihood and cap.

| Argument of `train.py` | Default for `ss2p2i` before | Default for `ss2p2i` now | Default for every other decoder (unchanged) |
|---|---|---|---|
| `--compensator` | `endpoint` | `quadrature` | `endpoint` |
| `--count-untyped` / `--no-count-untyped` | off | on | off |
| `--ss2p2-wnorm-cap` | 6.0 | 14.0 | 6.0 |

- **How it works.** The parser leaves the three arguments at `None`, and `resolve_decoder_defaults` fills them from the decoder type after parsing (`train.py:324-348`, called at `train.py:604`). A value given on the command line is always kept, so `--compensator endpoint`, the new `--no-count-untyped` and an explicit cap still work for ablations. The resolved values are printed at start-up for `ss2p2i` and are written to `config.json` as before (`train.py:669,683,688`).
- **One exception.** With `--mc-compensator` the per-gap rule is not switched on, because the model refuses the two together (`volume_set_mtpp.py:1252-1253`).
- **Parser.** The argument definitions moved into `build_parser()` (`train.py:351`), so that a test can read the real parser. `main()` is otherwise unchanged.
- **Test.** `test_train_defaults_follow_the_decoder` in `tests/test_ss2p2i.py` parses the real command line and checks the three defaults for `ss2p2i`, for `ss2p2`, `s2p2` and `hawkes`, for explicit overrides in both directions, and for `--mc-compensator`. All 12 tests in the file pass.
- **Command-line run.** `train.py` was started seven ways against an empty data directory and the `config.json` it writes was read back. `--decoder-type ss2p2i` alone gives `quad_compensator` true, `count_untyped_arrivals` true and `ss2p2_wnorm_cap` 14.0. `--decoder-type ss2p2` alone and no arguments give false, false and 6.0, as before. No model was trained with the new defaults.

What the change leaves as it was:

- **Existing scripts.** Every run script in `scripts/` that uses `ss2p2` or `ss2p2i` passes its cap explicitly, and `scripts/ss2p2i_cbse.sh` passes all three settings explicitly, so their behaviour is the same.
- **Models built by hand.** A model built through `create_volume_set_mtpp` from a config that lacks `quad_compensator` or `count_untyped_arrivals` still gets the endpoint rule and typed arrivals only (`volume_set_mtpp.py:1247,1255`). Checkpoints written by `train.py` always store both keys.
- **Sampler.** `stylized_facts.py` still defaults to `--sampler inversion` and `--context-mode window` for every checkpoint. The exact thinning sampler needs `--context-mode carried` and `--rollout-duration`, so making it the default for `ss2p2i` checkpoints is a separate change.
- **Vocabulary.** The default stays at 68 types.

## 10. Later on 25 November: a grid option and a run at millisecond memories

A run was requested with `z_max = 6` and channel memories of 0.2, 2 and 20 ms on the book-rule event sets (Coinbase BTC, ETH and SOL, 45 days). Two things in this report bear on it.

- **Reported metrics (4.2).** The grid of `genuine_eval.py` starts at 0.1 ms and counts no mass before its first point, so it cannot see a 0.2 ms channel. Its first point is now an option, `--dt-grid-min` (default 1e-4 s, the old grid). On real book-rule ETH gaps (1 January 2026; median gap 1.4 ms) with an untrained model at these memories, the old 32-point grid is 0.7% low in total and 6.6% off at the median gap; a 64-point grid from 1e-6 s is within 0.01% in total and 0.1% at the median gap. The run uses 64 points from 1e-5 s. The training rule (8 nodes, 3 decades) is 0.018% low in total on the same data, and the eval-mode rule (32 nodes, 5 decades) 5e-8.
- **T12 at these memories.** `physics_spec/t12_ms_memories.py` repeats the first half of T12 with memories 0.2 / 2 / 20 ms, `z_max = 6` and 68 types: 8,192 paths of 5 s, `Z` and `D` read at 38 fixed times per path. Mean `q - D` is +0.0041 with standard error 0.0028 (1.5 standard errors), against a mean `q` of 0.656, so the standard error is 0.43% of mean `q`. Per channel: +0.0022 ± 0.0016, +0.0009 ± 0.0013, +0.0010 ± 0.0010. The sampler's time-averaged cross/self ratios are -0.0001, +0.0004 and +0.0019. PASS.

The run itself is described in `scripts/ss2p2i_book.sh`; its results are outside the scope of this report.
