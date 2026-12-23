# Recovered conversation: SS2P2 interference channel and photon counting

Verbatim text of the user and assistant messages, copied from the Claude Code session transcripts on 2026-11-25. Times are UTC. Tool calls, tool output and three one-line progress notes are left out. Statuses, line numbers and results are those of 19 and 20 November 2026 and were not re-run.


---

# Session 1: how the model maps onto photon counting

Session id `724df2b4-d6c5-4e21-a57d-ea032838bcca` (reopen with `claude --resume 724df2b4-d6c5-4e21-a57d-ea032838bcca` from the repo folder).


---

### User, 2026-11-19 09:36 UTC

We have the full model right now. How is the model modelling photon counting


---

### Claude, 2026-11-19 09:37 UTC

The model treats it as a square-law detector on a real, signed field, but with feedback that a real photon counter does not have. "Photon counting" is my reading of your analogy; neither the code nor the method draft uses the term.

## The mapping

| Optics | Model | Where |
|---|---|---|
| Field amplitude in mode r | `Z_r(t)`, signed, linear in the past jumps | `_channel_scan`, `ss2p2i_decoder.py:210` |
| Mode lifetime / coherence time | fixed memory `1/ω_r` (2, 20, 200 s by default) | `omega` buffer |
| An emitter adding amplitude | an arrival adds `J_i = a_{e_i} − ā(t_i)`, the surprise relative to the mark head's prediction | `_jumps`, `:193` |
| Intensity at the detector | `q_t = ‖Z_t‖² = D_t + I_t` (self terms plus pairwise cross terms) | `channel_term`, `:167` |
| Incoherent sum of intensities | the twin: `q_t = Σ_r D_r`, where `D` jumps by `J²` and decays at `2ω_r` | `--intf-mode self` |
| Detector response and saturation | `λ = ς·softplus(c − softplus(c − z_raw))`, with `z_raw = wᵀg_t + b + q_t` | `ground_intensity`, `:182` |
| Background / dark counts | the backbone term `wᵀg_t + b`, which keeps the rate above a floor | `_pre_activation`, `:176` |
| The photocounts | the order arrivals, drawn by exact Ogata thinning against the constant ceiling `ς·softplus(c)` | `--sampler thinning-exact` |

So an arrival is a "click" whose probability per unit time rises with the squared amplitude. Same-sign jumps add before squaring and raise the rate sharply; opposite-sign jumps cancel and leave little.

## Where it is not photon counting

- **The clicks feed the field.** In Mandel-type photodetection the field is exogenous and the counts are a Cox process. Here every count gets a mark and that mark kicks `Z`, so the process is self-exciting.
- **The field is real, not complex.** There is no phase rotation in `Z`, only sign, so interference is agree/cancel with no fringes. The oscillatory, phase-carrying version lives in the S2P2 backbone modes, not in this channel.
- **Intensity is not the rate.** `‖Z‖²` is added to the pre-activation alongside the backbone and then passed through the bounded head. It is only proportional to the rate in the head's linear regime, and near the cap constructive superposition is clipped.
- **Jumps are centred.** Under the model's own marks the cross term has mean zero (Proposition 3), so on average the intensity equals the incoherent sum. The cross terms only add fluctuations, which is the analogue of bunching in chaotic light: the same mean, but super-Poisson counts.

## What the trained model actually does

In the runs read on 2026-11-19 this detector is nearly dark in simulation. The full arm's `E[Z²]` is about 0.003, and the fit shrank the signed amplitudes from 1.0 to about 0.5 α. The Fano improvement showed up in the base arm too, so it comes from the training changes (z_max 14, quadrature, exact thinning), not from the channel.

On real ETH data the picture is the opposite: cross terms are 0.5x to 180x the self terms across memories of 0.5 to 2000 s. Real order flow is far more "coherent" than what the model emits, because the mark head misses the residual sign persistence.


---

# Session 2: cross-check of the code against the photon-counting brief

Session id `3434cff7-682e-4366-a2cb-e50ce530287d` (reopen with `claude --resume 3434cff7-682e-4366-a2cb-e50ce530287d` from the repo folder).


---

### User, 2026-11-19 09:48 UTC

# Cross-check brief: SS2P2 interference channel vs the photon-counting picture

## What I need from you

Read the implementation of the interference channel in this repo and check it against this brief.

- Do not change any code. Report only.
- For every item in sections 2 to 5, answer PASS, FAIL, DIFFERS (implemented, but another way) or NOT FOUND, with file and line.
- Run the numeric tests in section 6 and report the numbers you get.
- If the code implements a different variant on purpose (for example uncentered jumps), say which, and still run every check that applies.

Context: SS2P2 is a marked point process model of a limit order book with 62 event types. A state-space backbone gives a state `h_t` (64 numbers). A rate head gives the arrival rate `lambda(t)`. A mark head gives `p(e | t)` over the 62 types. The interference channel is an addition to the rate head.

## 1. One-sentence summary

The model copies the arithmetic of photon counting (amplitudes add, the rate reads their square, the state jumps at events and relaxes in closed form between them, rates are bounded) but not its probability bookkeeping (no normalization, no phases, no silent update tied to the rate).

## 2. The physics being imitated

A monitored quantum system emits photons. Each detector click is an event.

- P1. The system holds amplitudes. They are signed (complex) and add linearly.
- P2. The click rate is a squared amplitude: `rate_e = |L_e psi|^2`.
- P3. Amplitudes add before squaring, so `|c1 + c2|^2 = |c1|^2 + |c2|^2 + 2 Re(conj(c1) c2)`. The last term is interference: positive when contributions agree, negative when they oppose.
- P4. The state is conditioned on the click record: closed-form evolution between clicks, a jump at each click.
- P5. Rates are bounded, so clicks can be sampled exactly.
- P6. Destroying the phase relations (dephasing) deletes the interference term and leaves a classical counting process.

## 3. What the model takes, and what it does not

Taken. Each must be present in the code.

| ID | Photon counting | Model | What must hold in the code |
|---|---|---|---|
| B1 | Click in detector channel e | Arrival of type e, 62 types | The amplitude table has 62 columns in exactly the same type order as the mark head's softmax output |
| B2 | Amplitudes add linearly (P1) | State `Z` with R entries; each event adds a signed vector | `Z` changes only by decay and by adding a jump. No LayerNorm, tanh, clamp or norm division is ever applied to `Z` |
| B3 | Rate is a squared amplitude (P2) | `q = sum_r Z_r^2` is added to the rate pre-activation | `q` is computed from `Z` exactly this way and is never negative |
| B4 | Interference term (P3) | `q = D + I`: self terms plus cross terms between pairs of past events | The numeric identity in test T3 holds; the cross term can be negative |
| B5 | State conditioned on the record (P4) | Closed-form decay between events, additive jump at events | Event-time quantities use the state before that event's own update (left limit) |
| B6 | Bounded rates, exact sampling (P5) | Smooth cap gives `lambda < lambda_bar`; thinning under that constant | No code path returns a rate that skips the cap |
| B7 | Dephasing (P6) | Ablation twin that keeps self terms only | Twin state as in S14 |

Not taken. Each must be absent. These are deliberate departures, not bugs, so do not flag their absence.

- N1. No normalization. `Z` is never renormalized. There is no density matrix and no trace.
- N2. Real amplitudes only. No complex numbers, no phases, no rotation or Hamiltonian acting on `Z`. `Z` is never multiplied by a matrix.
- N3. The jump is additive (`Z += J`). It is not a multiplicative update followed by renormalization.
- N4. Decay rates are fixed settings, not tied to the rate. Silence is not a Bayesian update. So the compensator is not read off a norm; it is a numerical integral of `lambda`.
- N5. Marks come from a separate softmax head on `h_t`. They are not computed from `Z`.
- N6. The squared term is one input to a neural rate head. It is not the rate itself. `Z` is not fed back into the backbone.
- N7. Jumps are centered by the mark head's prediction. Photon counting has no counterpart for this.

## 4. Specification

Symbols: `A` is the amplitude table, shape `[R, 62]`. `omega` has R positive entries. `Z` has R entries per sequence. `softplus(x) = log(1 + exp(x))`.

```
S1  abar(t) = A @ p(. | t)                      p from the mark head, gradient stopped
S2  J_i     = A[:, e_i] - abar(t_i)             untyped arrival: J_i = 0
S3  at an event:      Z <- Z + J_i
    between events:   Z_r(t_i + u) = Z_r(t_i+) * exp(-omega_r * u)
S4  q = sum_r Z_r^2
    between events:   q(t_i + u) = sum_r Z_r(t_i+)^2 * exp(-2 * omega_r * u)
S5  o = sigmoid(W_o h + b_o);  g = o * tanh(h);  z_raw = w . g + b + q
S6  z = z_max - softplus(z_max - z_raw);  lambda = sigma * softplus(z)
    ceiling: lambda_bar = sigma * softplus(z_max)
S7  left limits: lambda(t_i), p(. | t_i) and abar(t_i) use h and Z from before event i's own update
S8  log-likelihood = sum_i [ log lambda(t_i) + log p(e_i | t_i) ] - integral of lambda
    integral: Q-node quadrature per gap, with q exact at each node by S4
S9  gradients: timing terms (log lambda, integral) train the rate head, A and the backbone
               the mark term trains the mark head and the backbone
               timing terms must not reach the mark head (this is what S1's stop does)
S10 truncated BPTT: Z is carried across windows with the backbone state, detached at the boundary
S11 initialization: A is not zero. A[e, r] = s_e * alpha_r
    s_e = +1 for a market order that consumes the ask and for an inside-spread order on the bid
    s_e = -1 for a market order that consumes the bid and for an inside-spread order on the ask
    s_e =  0 for limit and cancel orders
    alpha_r = sqrt(2 * omega_r * q0 / (R * rho * m))    m = arrival rate, rho = share of arrivals with s_e != 0
S12 sampling by thinning: propose at rate kappa * lambda_bar, accept with probability lambda(t) / lambda_bar,
    then draw e from p(. | t) and apply S1 to S3
S13 calibration: kappa multiplies the rate only (sigma -> kappa * sigma). It does not touch A, omega or p
S14 twin (ablation): D_r decays at rate 2 * omega_r, and D_r <- D_r + J_{i,r}^2 at each event.
    Use sum_r D_r in place of q in S5
```

Proposed defaults, not yet tuned. Report the values the code uses; do not judge them: `R = 3`, memories `1/omega = 2, 20, 200` seconds held fixed, `q0 = 0.06`, `z_max = 14`, `Q = 8` in training and 32 at evaluation.

## 5. Common ways this goes wrong

Check each explicitly.

1. `Z` is passed through LayerNorm or tanh, or concatenated into `h` before the head.
2. `q` is added after the cap, or outside the softplus, so the ceiling no longer holds.
3. An event's own jump is applied before its own `log lambda(t_i)` is read.
4. Wrong decay factor: `q` decayed with `exp(-omega u)`, or `Z` decayed with `exp(-2 omega u)`.
5. `abar` is computed from post-event probabilities, or with gradients attached, or over a vocabulary that includes a padding or untyped index.
6. The twin jumps by `A[:, e]^2` and not by `J^2`.
7. `kappa` is applied to `q`, to `A`, or twice in the thinning acceptance. (Folding `kappa` into `sigma` everywhere is fine: then the acceptance is the scaled rate over the scaled ceiling.)
8. `A` is initialized to zeros. The gradient of `q` with respect to `A` is zero there, so it never moves.
9. `Z` is reset at window boundaries and not carried.
10. An untyped arrival adds a jump.

## 6. Numeric tests

Use double precision. Tolerance 1e-3 on rates, 1e-5 on states.

**T1. Trace.** One channel (`R = 1`), `omega = 0.5`. Two types only: buy with amplitude `+0.5`, sell with `-0.5`, equally likely, so `abar = 0`. Force the backbone term to zero (`w = 0`, `b = 0`) so `z_raw = q`. `sigma = 40 / ln 2 = 57.70780`, `z_max = 14`. Events: buy at 0.0, buy at 0.5, buy at 1.0, sell at 1.5. `D` is the twin state of S14.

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

The log-likelihood must use the "before" rates at the four event times: 40.0000, 44.5409, 55.4885, 70.1046.

**T2. Centering.** `R = 2`, three types, `A = [[0.08, -0.08, 0.0], [0.03, 0.03, -0.05]]`, `p = [0.5, 0.3, 0.2]`. Expected: `abar = [0.016, 0.014]`; `J(e=0) = [0.064, 0.016]`; `J(e=1) = [-0.096, 0.016]`; `J(e=2) = [-0.016, -0.064]`; and `sum_e p_e * J(e) = [0, 0]`.

**T3. Interference identity.** In T1 just after the sell, `q - D = -0.365474`. Confirm it equals the brute-force sum over pairs of past events, `2 * sum_{i<j} J_i J_j exp(-omega (2t - t_i - t_j))`. It is negative because the sell cancels the buys.

**T4. Ceiling.** With `sigma = 57.70780` and `z_max = 14`: `lambda_bar = 807.9093`, which is 20.1977 times the neutral rate. Feed `z_raw = 1e6`: the rate must be finite and at most 807.9093. Equality is acceptable in floating point. No NaN, no inf.

**T5. Left limit.** Change the type of event i only. `lambda(t_i)`, `p(. | t_i)` and `abar(t_i)` must not change.

**T6. Gradient routing.** The gradient of the timing terms with respect to every mark-head parameter is exactly zero. With respect to `A` it is not zero.

**T7. Zero table.** With `A = 0`, the gradient of `q` with respect to `A` is zero.

**T8. Sign symmetry.** Flip the sign of one whole row of `A`. Every rate is unchanged.

**T9. Twin.** The twin state equals the brute-force self term `sum_i J_i^2 exp(-2 omega (t - t_i))`.

**T10. Thinning.** In a long roll-out, the share of proposals accepted equals the mean simulated rate divided by the ceiling.

**T11. Calibration.** With `kappa = 0.7`, the ceiling is `0.7 * lambda_bar`, and `p`, `abar` and `J` at a given state are unchanged.

**T12. Mean-neutral interference (optional, Monte Carlo).** In closed loop, with marks drawn from the model's own `p`, the mean of `q - D` at a fixed time is zero within three standard errors. A reference run of 400,000 paths gave +0.0009 with standard error 0.0012, against a mean `q` of 0.49. With centering switched off and trend-following marks, the same quantity is strongly positive and the rate sits near the ceiling.

## 7. Report format

1. A table: ID (B1 to B7, N1 to N7, S1 to S14, pitfalls 1 to 10), status, file and line, one-line note.
2. The numbers you obtained for T1 to T4, next to the expected ones.
3. Pass or fail for T5 to T12, with the measured values.
4. Every place where the code and this brief disagree, ranked by how much it would change the model's output.


---

### Claude, 2026-11-19 10:08 UTC

**Verdict:** the code implements the brief's centered variant (`--intf-mode full`), with the twin (`self`) and an `off` mode selectable on the same checkpoint. No item FAILS, T1–T12 all pass, and the repo's own 11 tests pass. The disagreements are in defaults and bookkeeping around the channel and are ranked in section 4. No repo file was changed.

## 1. Status table

All paths are under `volume_set_mtpp/` (`models/`, `training/`, `evaluation/`) unless they start with `scripts/`.

| ID | Status | Where | Note |
|---|---|---|---|
| B1 | PASS (DIFFERS in layout) | `ss2p2i_decoder.py:144,204,207`; `volume_set_mtpp.py:734`; `train.py:711` | Table is stored `[62, R]` (rows are types), indexed by the same argmax as the mark target; `p @ A` runs over the mark head's 62 outputs. |
| B2 | PASS | `ss2p2i_decoder.py:236-239,283` | `Z` changes only by decay and `+ J`; the only clamps are on elapsed time (225) and the decay exponent (282). |
| B3 | PASS | `ss2p2i_decoder.py:171` | `q = (Z*Z).sum(-1)`. |
| B4 | PASS | T3 | Cross term is negative in T3. |
| B5 | PASS | `ss2p2i_decoder.py:236-241,268` | Left states exclude the event's own jump (T5). |
| B6 | PASS | `ss2p2i_decoder.py:182-187`; `volume_set_mtpp.py:279-280` | One rate function, always capped; see 4.5 for a one-ulp float32 caveat. |
| B7 | PASS | `ss2p2i_decoder.py:172-173,237,239` | Twin as in S14. |
| N1 | PASS (absent) | `ss2p2i_decoder.py` | No normalization of `Z`. |
| N2 | PASS (absent) | `ss2p2i_decoder.py:226-227` | Real, elementwise decay only; no matrix acts on `Z`. |
| N3 | PASS (absent) | `ss2p2i_decoder.py:238` | Additive jump. |
| N4 | PASS (absent) | `ss2p2i_decoder.py:125`; `volume_set_mtpp.py:480-513` | `omega` is a fixed buffer; the compensator is numerical. |
| N5 | PASS (absent) | `ss2p2i_decoder.py:189-190` | The mark head reads the backbone columns only. |
| N6 | PASS (absent) | `ss2p2i_decoder.py:266-270` | The backbone is run without `Z`; `q` is one additive input to the head. |
| N7 | PASS (present) | `ss2p2i_decoder.py:205-208` | Jumps are centered. |
| S1 | PASS | `ss2p2i_decoder.py:205-207` | `p` is computed under `no_grad` from the left-limit state. |
| S2 | PASS | `ss2p2i_decoder.py:203,208` | Untyped arrivals get `J = 0`. |
| S3 | PASS | `ss2p2i_decoder.py:236,238,283` | |
| S4 | PASS | `ss2p2i_decoder.py:171,283,300-304` | `Z` is decayed by `exp(-omega u)`, then squared. |
| S5 | PASS | `ss2p2i_decoder.py:176-180` | |
| S6 | PASS | `ss2p2i_decoder.py:184-187`; `ss2p2_decoder.py:122-130` | |
| S7 | PASS | `ss2p2i_decoder.py:268`; `volume_set_mtpp.py:584-589` | |
| S8 | PASS with flags, DIFFERS by default | `volume_set_mtpp.py:617-620,634-648`; `train.py:473` | Quadrature is Gauss-Legendre on log-spaced nodes plus a first-sliver rectangle; the CLI default is the endpoint rule (4.1). |
| S9 | PASS | T6 | Exact zeros in both directions. |
| S10 | PASS | `volume_set_mtpp.py:563`; `train.py:167-171,209-211` | `[Z, D]` is carried detached and zeroed at lane starts. |
| S11 | PASS | `ss2p2i_decoder.py:49-76,144`; `train.py:709-727` | `A = s_e * alpha_r`; `m` and `rho` are measured on the train split; MO side is the side hit (`process/event_construction_chunked.py:262-272`). |
| S12 | PASS (`thinning-exact`), DIFFERS by default | `stylized_facts.py:452,484-515,993` | The default sampler is `inversion` (4.1). |
| S13 | PASS | `world_model_diagnostics.py:138-143`; `stylized_facts.py:452` | `kappa` scales the rate and the ceiling only. |
| S14 | PASS | `ss2p2i_decoder.py:237,239,173` | |
| Pitfall 1 | PASS | `ss2p2i_decoder.py:160-165,177-180` | `[u, Z, D]` share one tensor as transport only; gate, tanh and mark head read `u`. |
| Pitfall 2 | PASS | `ss2p2i_decoder.py:180,186` | `q` is added before the cap. |
| Pitfall 3 | PASS | T1, T5 | |
| Pitfall 4 | PASS | `ss2p2i_decoder.py:227-228,283` | |
| Pitfall 5 | PASS | `ss2p2i_decoder.py:205-207` | Left limit, no gradient, 62 outputs with no padding index. |
| Pitfall 6 | PASS | T9 | Twin increment equals `J^2`, and differs from `a_e^2` by up to 5.2e-3. |
| Pitfall 7 | PASS | T11 | |
| Pitfall 8 | PASS | `ss2p2i_decoder.py:144` | 22 signed rows are non-zero; the 40 limit/cancel rows start at zero as S11 says, and still receive gradient (1.4e-1). |
| Pitfall 9 | PASS | `train.py:209-211` | |
| Pitfall 10 | PASS | `ss2p2i_decoder.py:208` | |

Values the code uses:
- **Channel:** `R = 3`, memories 2 / 20 / 200 s (fixed), `q0 = 0.06`.
- **Cap:** `z_max = 14` in the decoder and in `scripts/ss2p2i_cbse.sh:71`; the `train.py` CLI default is 6.0.
- **Quadrature:** `Q = 8` in training over 3 decades, 32 in eval mode over 5 decades.
- **Scale:** `sigma` is learned, initialised at `m / ln 2`.
- **Width:** hidden size 64 in the run script.

## 2. T1 to T4

**T1.** Obtained values are below. Every entry equals the brief's table in all printed digits; the largest deviation is 4.8e-7 on states and 4.4e-5 on rates.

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

- **Log-likelihood:** `compute_loss` gives 15.751449 for the four `log lambda` terms. The "before" rates give 15.751452; the "after" rates would give 16.440170.
- **Integral over [0, 3.5]:** 178.590912 with 32 nodes and 178.590885 with 8 nodes, against an adaptive reference of 178.590924.

**T2.** All obtained values equal the expected ones.

| Quantity | Obtained |
|---|---|
| `abar` | [0.016, 0.014] |
| `J(e=0)` | [0.064, 0.016] |
| `J(e=1)` | [-0.096, 0.016] |
| `J(e=2)` | [-0.016, -0.064] |
| `sum_e p_e J(e)` | [6e-18, -2e-18] |

**T3.** `q - D` from the code is -0.365474, the brute-force pair sum is -0.365474, and the expected value is -0.365474.

**T4.**
- **Ceiling:** 807.9093 (expected 807.9093), which is 20.1977 times the neutral rate (expected 20.1977).
- **Saturation:** with `z_raw` of 1e6, 1e30, 1e60 and inf, in both modes, the double-precision rate is 807.909271, finite and below the ceiling.
- **Float32:** the rate is 807.909302, finite, but 2.1e-5 above `rate_bounds()` (see 4.5).

## 3. T5 to T12

| Test | Result | Measured |
|---|---|---|
| T5 | PASS | Changing event i (to MO_b, LO_b_L1 or untyped; scan and loop paths) leaves `lambda`, `p`, `abar` and `[u, Z, D]` at events up to i with difference exactly 0. At i+1, `lambda` moves by 6 to 16 ev/s. |
| T6 | PASS | Timing terms only: gradient is exactly 0 on all four mark-head tensors (quadrature and endpoint, both modes); 2.9 on the amplitudes, 25 on `w`, 12 on the backbone. Mark term only: exactly 0 on the amplitudes and `w`. |
| T7 | PASS | With `A = 0`: `q = 0` and max `dq/dA` is 0 in both modes. |
| T8 | PASS | Flipping channel 1 for all 62 types changes rates at and between events by exactly 0; the loss is identical to 10 decimals; `Z_1` flips sign (max 0.67). |
| T9 | PASS | Max difference between `D` and the brute-force self term is 1.4e-16 over 60 left limits and three later times. |
| T10 | PASS | Mode `full`: accepted share 0.063461 against rate/ceiling 0.063537 (246,393 arrivals; difference -0.12%, about 0.6 standard errors). Mode `self`: 0.054010 against 0.054019. |
| T11 | PASS | `lam_star` is 565.5365, equal to 0.7 × 807.9093. Rate ratio is 0.7000000; differences in `p`, `abar`, `J`, state, `A` and `omega` are exactly 0. Accepted share is 0.048154 against 0.048139. |
| T12 | PASS (first half); second half partly run | 2,048 paths at t = 20 s: mean `q - D` is -0.0010 with standard error 0.0164, against a mean `q` of 0.400. Per channel: -0.0107 ± 0.0084, +0.0086 ± 0.0100, +0.0011 ± 0.0020. |

T10 to T12 used a random-weight 62-type model with `z_max = 14`, amplitudes doubled and a buy bias in the mark head so that `abar` is not zero.

For the second half of T12, the code has no switch for centering, so I patched it off inside the test script only. Marks still came from the model's own biased `p`, not trend-following marks. Result over 128 paths at t = 10 s: mean `q - D` is +221 and the rate is 319 ev/s and climbing toward the 808 ceiling.

## 4. Disagreements, ranked by effect on output

1. **CLI defaults do not give the brief's model.** The run script `scripts/ss2p2i_cbse.sh:71,83,92` sets all four of these correctly, so the submitted runs match the brief; a bare `--decoder-type ss2p2i` run would not.
   - `--compensator` defaults to `endpoint` (`train.py:473`). On my test model that rule is 8.7% low in total.
   - `--ss2p2-wnorm-cap` defaults to 6.0 (`train.py:522`) and overrides the decoder's 14.
   - `--count-untyped` is off, so `log lambda` is summed at typed arrivals only.
   - `stylized_facts.py --sampler` defaults to `inversion` (`stylized_facts.py:993`).
2. **Reported test metrics use a different integral.** `genuine_eval.py:129-165` computes time NLL, mean compensator mass and KS with a trapezoid on a 32-point log grid from 1e-4 to 60 s. The 32-node per-gap rule is used only in the eval-mode loss. On a random-weight model with fast transients the grid rule is 0.35% low in total, 0.5% median per gap and 11% at worst. That is indicative only; I did not measure it on a trained checkpoint.
3. **Records with several types jump by one type only.** The jump uses the first active type in vocabulary order (`ss2p2i_decoder.py:204`), the same one the mark likelihood scores. Limit and cancel types come first in the vocabulary, so a record holding both a limit order and a market order jumps as a limit order. The brief assumes one type per arrival. I did not measure how common such records are.
4. **One arrival per window is counted twice in the loss.** Each window's target is the next window's first input (`data_loader.py:443-456`). The carried state is correct, but `log lambda`, `log p` and the gap integral of 1 arrival in 1,024 enter the loss twice.
5. **Float32 ceiling is exceeded by one rounding step.** At saturation the float32 rate is 2.1e-5 ev/s (2.6e-8 relative) above `rate_bounds()`. The sampler tolerates it: its guard is at 1 + 1e-4 (`stylized_facts.py:529`).
6. **Legacy `--sampler thinning` is not exact.** It clamps the acceptance ratio and force-accepts the 200th proposal (`stylized_facts.py:380,386`). It is selectable but the run script does not use it.
7. **Gradient clipping is global** (`train.py:193`). Timing gradients never reach the mark head, but they do change the clip factor applied to its update.
8. **Negligible:**
   - `log(lambda + 1e-8)` (`volume_set_mtpp.py:618,663`).
   - Gaps are clamped at 1e4 s in the event scan but not on the query path (`ss2p2i_decoder.py:225,297`).
   - `Z` is stored in float32 between windows.

The two test scripts are outside the repo:
- `/private/tmp/claude-502/-Users-Ryan-ucl-thesis-simulation/3434cff7-682e-4366-a2cb-e50ce530287d/scratchpad/brief_checks.py`
- `/private/tmp/claude-502/-Users-Ryan-ucl-thesis-simulation/3434cff7-682e-4366-a2cb-e50ce530287d/scratchpad/brief_sampler_checks.py`

Run either from the repo root with `PYTHONPATH=.`; the scratchpad is temporary, so copy them if you want to keep them.


---

### User, 2026-11-19 10:16 UTC

ID: S8
Status: PASS with flags, DIFFERS by default
Where: volume_set_mtpp.py:617-620,634-648;
  train.py:473
Note: Quadrature is Gauss-Legendre on log-spaced
  nodes plus a first-sliver rectangle; the CLI
  default is the endpoint rule (4.1).


. Tell me more about it


---

### Claude, 2026-11-19 10:17 UTC

S8 is the likelihood line of the brief: `sum_i [log lambda(t_i) + log p(e_i | t_i)] - integral of lambda`, with the integral done by Q-node quadrature per gap. The code can compute exactly that, but only when two flags are passed; without them it computes a different integral and a different sum.

## What the code does with the flags on

With `--compensator quadrature`, `compute_loss` integrates each gap separately (`volume_set_mtpp.py:634-648`, rule in `gap_compensators`, `480-513`):

```
u_k = gap * exp(x_k),   x_k = Gauss-Legendre nodes on [-d ln 10, 0]
integral ≈ gap * [ 10^-d * lambda(u_1)  +  sum_k w_k * (u_k / gap) * lambda(u_k) ]
```

- **Node placement:** the nodes are spaced evenly in log time, so they crowd just after the event, where the rate changes fastest. They span the last `d` decades of the gap.
- **First sliver:** the piece from 0 to `gap * 10^-d` is not covered by the nodes, so it is charged as a rectangle at the first node.
- **Settings:** 8 nodes over 3 decades while training, 32 nodes over 5 decades whenever the model is in eval mode. The node counts are CLI flags; the decades are config keys only.
- **Exactness at nodes:** each node's state comes from `hidden_from_right` (`ss2p2i_decoder.py:300-304`), which relaxes the backbone and decays `Z` in closed form. So `q` is exact at every node, as S8 requires.
- **Gap starts:** gap i starts from the state after event i-1; the first gap starts from the carried state. A zero-length gap contributes exactly 0.

The brief only says "Q-node quadrature", so the log-spaced rule is a choice the brief leaves open. Measured accuracy:

| Case | 8 nodes | 32 nodes |
|---|---|---|
| T1 trace, integral over [0, 3.5] (reference 178.590924) | 178.590885 | 178.590912 |
| Random-weight model with fast transients, worst gap | 2.4e-5 relative | 3.9e-10 relative |

## What happens by default

`--compensator` defaults to `endpoint` (`train.py:473`). The integral then becomes `lambda(t_i-) * dt_i` (`volume_set_mtpp.py:658`): one sample per gap, taken at the end of the gap.

That is biased, not just coarse. After an event the rate usually relaxes downward, so the end of the gap is where it is lowest. The integral is under-charged, and maximum likelihood responds by inflating the rate. On my test model the endpoint rule was 8.7% low in total and up to 25% low on single gaps; the repo's own test prints 7.5% and 6.6% low.

The second default is the sum, which is why I cited lines 617-620. Without `--count-untyped`, `log lambda` is added only at typed arrivals, while the integral still covers every gap. The brief's sum runs over all arrivals.

A bare `--decoder-type ss2p2i` run therefore trains on:

```
sum over typed arrivals of log lambda  -  sum_i lambda(t_i-) * dt_i
```

The run script passes both flags (`scripts/ss2p2i_cbse.sh:83`), so the submitted runs use the brief's likelihood.

## Three smaller S8 points, already in section 4

- **Reported metrics:** `genuine_eval.py` uses its own 32-point trapezoid grid, not this rule (4.2).
- **Window boundaries:** one arrival per 1,025-arrival window is counted twice (4.4).
- **Log floor:** the code takes `log(lambda + 1e-8)`, which is negligible at these rates.

## If you want the defaults to match the brief

`train.py:642` already forces the consistent query path whenever the decoder is `ss2p2i`. The same pattern would work for the quadrature and for counting untyped arrivals, so the channel could not be trained on the endpoint rule by accident. I left it alone because the brief said report only; say if you want it changed.


---

### User, 2026-11-19 10:43 UTC

Test: T12
Result: PASS (first half); second half partly run
Measured: 2,048 paths at t = 20 s: mean q - D is -0.0010 with
  standard error 0.0164, against a mean q of 0.400. Per
  channel: -0.0107 ± 0.0084, +0.0086 ± 0.0100, +0.0011 ±
  0.0020.


Tell me more about it


---

### Claude, 2026-11-19 10:44 UTC

T12 checks the property the centering exists to give: when the model generates its own marks, the cross terms average to zero, so the interference neither raises nor lowers the mean rate. It passed, but my run is much looser than the brief's reference run, and its second half was only approximated.

## Why the quantity should be zero

`q - D` is the cross-term part of `q`: the sum over pairs of past events of `J_i * J_j` times a decay weight. Each jump is `A[:, e_i] - abar(t_i)`, and `abar` is the mean of `A[:, e]` under the same `p` the mark is drawn from. So given everything before `t_i`, the jump has mean zero, and every pair product averages to zero. This holds at any fixed time, even though `q` feeds back into the rate, because the arrival time is fixed before the mark is drawn.

## How I ran it

- **Model:** the repo's 62-type decoder with random weights, `z_max = 14`, memories 2 / 20 / 200 s. I doubled the amplitudes and added a buy bias to the mark head, so `abar` is clearly non-zero and the centering has real work to do.
- **Simulation:** the repo's exact thinning sampler from a cold state, 2,048 paths of 20 s, about 906 arrivals per path at 45.3 ev/s.
- **Readout:** I replayed each simulated stream through the decoder and read `Z` and `D` at t = 20 s, then took `sum_r Z_r^2 - sum_r D_r` per path.

## Results

| Channel | mean Z² | mean D | mean (Z² − D) | Standard error | In standard errors |
|---|---|---|---|---|---|
| 2 s | 0.18824 | 0.19893 | -0.01069 | 0.00836 | -1.3 |
| 20 s | 0.17615 | 0.16756 | +0.00859 | 0.00998 | +0.9 |
| 200 s | 0.03553 | 0.03445 | +0.00108 | 0.00197 | +0.5 |
| Total | 0.39992 | 0.40094 | -0.00101 | 0.01636 | -0.06 |

Two side checks agree:
- **Mean of `Z`:** zero in every channel (-0.0035 ± 0.0096, +0.0011 ± 0.0093, +0.0002 ± 0.0042).
- **Time-averaged cross/self ratio:** the sampler's own figure, taken over the whole 20 s, is +0.003, -0.008 and -0.018 per channel.

The 200 s channel is small because it has not warmed up: 20 s into a 200 s memory gives about 18% of the stationary level, which matches 0.034 against roughly 0.17–0.20 in the other two. The property holds at any fixed time, so this does not invalidate the test, but the slow channel was not tested at its stationary size.

## How strong the evidence is

The standard error is 4.1% of mean `q`. The brief's reference run had 0.0012 on a mean `q` of 0.49, which is 0.24%, from about 200 times as many paths. My run would catch a cross term above roughly 12% of `q` (three standard errors); it would not catch a bias of a few percent. A single path's `Z²` is very noisy, so only more paths tighten this, and the 2,048 here took 8 minutes on this machine.

## The second half

The brief's contrast is centering off with trend-following marks. The code has no switch for centering, so I replaced the jump function inside the test script with the uncentered `A[:, e]`. The marks still came from the model's own biased `p`, not from trend-following marks: the mark head reads only the backbone state, so trend following would need a trained or hand-built head.

Over 128 paths of 10 s, mean `q - D` was +221 ± 15, mean `q` was 225, and the rate averaged 319 ev/s against a ceiling of 808. This shows the mechanism the brief describes, where non-zero-mean jumps accumulate and push the rate toward the ceiling. It does so through a constant buy bias, not through trend following.

## What T12 does not cover

It tests the model's own samples. On real data the marks are not drawn from `p`, and the earlier real-ETH probe (18 Nov, not re-run today) found cross terms of 1.2, 7.7 and 44 times the self terms for the 2, 20 and 200 s memories under teacher forcing. A T12 pass says the code centers correctly; it says nothing about whether the cross terms vanish on data.

If you want the first half at the reference run's precision, the two-type `R = 1` setup from T1 would get to a few hundred thousand paths far faster than the 62-type model; say if you want it.


---

### User, 2026-11-20 10:52 UTC

ID: S8
  Status: PASS with flags, DIFFERS by default
  Where: volume_set_mtpp.py:617-620,634-648;
    train.py:473
  Note: Quadrature is Gauss-Legendre on log-spaced
    nodes plus a first-sliver rectangle; the CLI
    default is the endpoint rule (4.1).


. Please explain this to me


---

### Claude, 2026-11-20 10:52 UTC

S8 is the brief's requirement on the timing part of the training loss. The code can meet it, but only when two command-line flags are set, and without those flags it computes something else. That is what "PASS with flags, DIFFERS by default" means.

**What S8 asks for.** The timing log-likelihood of a point process has two parts: the sum of `log lambda(t_i-)` over arrivals (the rate just before each arrival), minus the integral of `lambda` over the whole stream (the compensator). The brief wants the integral computed accurately within every gap between arrivals, because in this model the rate moves inside a gap: after each arrival `Z` jumps, and then `Z`, `D` and the backbone state relax until the next arrival.

**What the code does with the flags** (`volume_set_mtpp.py:634-648`, switched on by `--compensator quadrature`). For each gap it evaluates the rate at a few interior times and takes a weighted sum:

```
integral ≈ gap * [ 10^-d * lambda(u_1) + sum_k w_k * (u_k / gap) * lambda(u_k) ],   u_k = gap * exp(x_k)
```

The nodes `u_k` are spaced evenly in log time over `d` decades, so most of them sit just after the previous arrival, where the rate changes fastest. The weights `w_k` are Gauss-Legendre weights in the log variable. The log grid cannot reach time zero, so the first sliver `[0, gap * 10^-d]` is covered by a rectangle that uses the rate at the first node. Training uses 8 nodes over 3 decades and evaluation uses 32 nodes over 5 decades. On a random-weight model, against a 256-node reference, the 8-node rule was off by 2.6e-6 in total and at most 2.4e-5 in any one gap.

**What the code does by default** (`train.py:473`, `--compensator endpoint`, applied at `volume_set_mtpp.py:658`). It replaces each gap's integral with `lambda(t_i-) * dt_i`, one rate value at the end of the gap times the gap length. The rate at the end of a gap is usually the lowest in that gap, since the excitation has had the longest time to decay, so this rule undercounts the integral. In the same comparison it was 8.7% low in total and up to 25% low in a single gap. A model trained this way is charged too little for high rates early in a gap.

**The second flag** (`volume_set_mtpp.py:617-620`, `--count-untyped`). Some arrivals carry none of the 62 types. With the flag, they contribute `log lambda` like any other arrival. Without it they are left out of the log sum while the integral still covers the time they occupy, so the two parts of the likelihood describe different sets of arrivals.

**Does this affect your runs?** No. `scripts/ss2p2i_cbse.sh:83` passes `--compensator quadrature --quad-nodes 8 --quad-nodes-eval 32 --count-untyped`, so the cluster runs used the likelihood the brief describes. The risk is only for a run started by hand with `--decoder-type ss2p2i` and no other flags, which would silently train on the endpoint rule with untyped arrivals dropped. The "(4.1)" in the note points to the first item in my ranked list of disagreements, which is this default.
