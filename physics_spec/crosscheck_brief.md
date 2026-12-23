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
