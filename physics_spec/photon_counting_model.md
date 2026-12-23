# Photon-counting form of the SS2P2 rate: design record and specification

Status on 2026-11-29. The model below is specified and its identities are checked on a toy example (`photon_model_check.py`). It is not implemented in `volume_set_mtpp/`, and no model has been trained with it. The paper's model is still the one in `crosscheck_brief.md` (`intf-full`, called physics_mimic). The paper describes this variant in Appendix E (`paper/section/photon_counting.tex`).

## 1. Starting point

The present rate (brief items S5, S6, S13):

```
rate(t) = kappa * s * softplus(z)
z       = c - softplus(c - z_raw)                 c = z_max
z_raw   = w . g(t) + b + ||Z(t)||^2
```

The photon-counting rate it imitates:

```
semiclassical detector    rate(t)   = eta * |E(t)|^2 + r_dark
monitored quantum system  rate_e(t) = |L_e psi(t)|^2            one rate per detector channel e
detector with dead time   rate_obs  = r / (1 + r * tau_d)       time-averaged, ceiling 1 / tau_d
```

Photon counting has no cap function. Its rate is bounded by the normalization of the state (finite systems) or by the dead time of the detector, and both saturate gradually. The softmin cap `z_max` stands in for normalization, which the present model dropped on purpose (N1 in the brief).

The present formula differs from the photon-counting rate in four places.

1. The square is one summand of a pre-activation that passes through two softplus functions (N6). In photon counting the squared amplitude is the rate.
2. The term `w . g(t) + b` is linear and sits outside the square.
3. The cap is a softmin on the pre-activation.
4. `kappa` and `s` already play the part of the detector efficiency and need no change.

## 2. The rate law alone

A formula that copies the rate law and nothing else:

```
E_bg(t) = V g(t) + b
I(t)    = d + ||E_bg(t)||^2 + ||Z(t)||^2
rate(t) = kappa * s * I(t) / (1 + I(t) / I_sat)
```

`d` is a dark-count constant, `||E_bg||^2` is background light in modes that do not interfere with the signal, and the saturation has the form of the dead-time law. The saturation copies the effect of a dead time and leaves out its mechanism. A real dead time forbids every gap shorter than `tau_d`, which the data rule out (10% of ETH book-rule gaps are below 0.16 ms, median 1.4 ms).

Three parts of the photon-counting process stay outside this formula.

- Gap 1. The background amplitude is a learned quantity. `g(t)` is the gated state of the backbone and follows no field equation.
- Gap 2. There is one total rate. The types come from a separate softmax head (N5).
- Gap 3. The decay is not tied to the rate. The memories are settings and the compensator is a numerical integral (N4).

## 3. Options for closing the gaps, and the choice

| Gap | Option A | Option B |
|---|---|---|
| 1. Background | read `E_bg` from the first backbone layer's linear state `x1(t)`, before LayerNorm, gate and tanh | the network sets a kick at each arrival; separate background modes decay at fixed rates |
| 2. Per-type rates | analyser vectors, `rate_e = (l_e . psi)^2` | mode spectra: each mode splits its intensity over types by a learned distribution |
| 3. Decay tied to rate | energy bookkeeping: weight mode `r` by `2 * omega_r`, compensator is the drop in `\|\|psi\|\|^2` | norm bookkeeping: add a non-decaying component of amplitude 1, compensator is the drop in `log(1 + \|\|psi\|\|^2)` |

Dependencies between the choices:

- Either option under 3 gives an exact compensator only if every amplitude relaxes linearly, so it needs an option under 1.
- 3 with 2A ties the decay to the analysers. Free analysers make the decay `(1/2) * sum_e l_e l_e^T`, and the memories become an output of the fit. Analysers built from an orthonormal matrix keep the memories as settings (M1 below).
- 3A has no ceiling and loses its closed form when a cap is added. 3B has the ceiling built in.
- 2B is the dephased twin of 2A: it keeps the squares of the modes and drops the products between modes.

The user chose 1B, 2A and 3B on 2026-11-29.

## 4. Specification

```
Settings   R channel modes and P background modes, each with a memory 1/omega_j   (j = 1..n, n = R + P)
           gamma_j = 2 * omega_j
State      psi = [ Z (R) | B (P) ]
Learned    Q [K, n] with orthonormal columns;  dark counts d_e > 0, d = sum_e d_e;  gain s > 0
           amplitude table A [K, R];  kick matrix V [P, H];  the backbone network

M1  analysers          l_e = Q[e, :] * sqrt(gamma)            so  sum_e l_e l_e^T = diag(gamma)
M2  between arrivals   psi_j(t_i + u) = psi_j(t_i+) * exp(-omega_j * u)
M3  type rates         rate_e(t) = kappa * s * [ (l_e . psi(t))^2 / (1 + ||psi(t)||^2) + d_e ]
M4  total rate         lambda(t) = sum_e rate_e(t)
                                 = kappa * s * [ sum_j gamma_j psi_j(t)^2 / (1 + ||psi(t)||^2) + d ]
M5  marks              p(e | t) = rate_e(t) / lambda(t)
M6  at arrival i of type e_i   (rates, p and abar read from the state before the update)
      Z <- Z + a_{e_i} - abar(t_i),   abar(t_i) = sum_e p(e | t_i) a_e     gradient stopped; untyped: no jump
      B <- B + V g(t_i+)              g = network output just after the arrival
M7  compensator, gap i kappa * s * [ log( (1 + ||psi(t_i+)||^2) / (1 + ||psi(t_{i+1}-)||^2) ) + d * (t_{i+1} - t_i) ]
M8  log-likelihood     sum_i log rate_{e_i}(t_i)  -  sum over gaps of M7        untyped arrival: log lambda(t_i)
M9  ceiling            lambda < kappa * s * (gamma_max + d)
M10 sampling           solve M7 = Exp(1) for the next arrival time, draw e from M5, apply M6
```

Where the three choices sit:

- 1B is the second line of M6. The network is evaluated only at arrivals, and `B` then decays by M2. `g = o * tanh(h)` is bounded, so every kick is bounded.
- 2A is M3 and M5. The softmax head and the rate head (gate read `w`, softmin) are gone. `log rate_e` replaces `log lambda + log p`.
- 3B is M1 with M7. Because the analysers sum to `diag(gamma)`, the total rate is `-kappa * s * d/dt log(1 + ||psi||^2)` plus the dark rate.

What became of the formula of section 2: `E_bg = V g + b` became the kicked field `B`; `I(t)` became `sum_j gamma_j psi_j^2`; `I_sat` became the normalization; `d` stayed. The constant `b` had to go, because a non-decaying amplitude that emits would break M7. The dark counts carry the baseline. The normalized rate equals `I / (1 + I / I_sat)` only when all modes share one decay rate. With several rates the numerator weights each mode by `gamma_j` and the denominator does not.

## 5. Properties

P-a. Type rates sum to the total. `sum_e (l_e . psi)^2 = psi^T (sum_e l_e l_e^T) psi = sum_j gamma_j psi_j^2` by M1.

P-b. Closed-form compensator. By M2, `d/du ||psi||^2 = -sum_j gamma_j psi_j^2`, so `d/du log(1 + ||psi||^2) = -sum_j gamma_j psi_j^2 / (1 + ||psi||^2)`. Integrating M4 over a gap gives M7. No quadrature is needed.

P-c. Ceiling. `sum_j gamma_j psi_j^2 <= gamma_max ||psi||^2 < gamma_max (1 + ||psi||^2)`, which gives M9. Mode `j` alone contributes less than `kappa * s * gamma_j`.

P-d. The total rate never rises inside a gap. With `w_j(u) = psi_j(t_i+)^2 exp(-gamma_j u)` and `S_k = sum_j gamma_j^k w_j`, the derivative of `S_1 / (1 + S_0)` is `(S_1^2 - S_2 (1 + S_0)) / (1 + S_0)^2`, and `S_1^2 <= S_2 S_0` by Cauchy-Schwarz. So `lambda(t_i+)` bounds the rate until the next arrival, and thinning under it is exact.

P-e. Mean-rate law. Let `N(t) = kappa * s * log(1 + ||psi(t)||^2)`. Between arrivals `N` falls at the rate `lambda - kappa * s * d`, so `N` is the expected number of arrivals still stored in the field if no further kick came. At arrival `i` it jumps by `dN_i`. Over a window, `N(T) - N(0) = -integral of (lambda - kappa s d) + sum_i dN_i`. For a stationary process with `n` the mean of `dN_i` per arrival,

```
mean rate = kappa * s * d / (1 - n)
```

This is the Hawkes form, with the dark rate as the baseline and `n` as the branching ratio. `n` falls as the field grows, because the same kick adds less to a logarithm that is already large, so the model limits itself.

P-f. Channel share at initialization (my derivation, not checked numerically). While `||psi||^2` is small, `dN_i` is about `kappa * s * (||psi + kick||^2 - ||psi||^2)`. A centered jump has zero mean under the model's own marks, so a signed arrival adds `kappa * s * ||J||^2` on average whatever the memory. With `a_{e,r} = s_e * alpha` in every channel and a signed share `rho`, the channel's part of `n` is `kappa * s * rho * R * alpha^2`. Setting it to `q0` gives `alpha = sqrt(q0 / (s * rho * R))`, which replaces S11. `q0` then means the share of arrivals triggered through the channel.

## 6. Correspondence with photon counting

| Model | Photon counting |
|---|---|
| `psi = [Z, B]` | amplitudes of the monitored system |
| `l_e` | jump operator `L_e` of detector channel e, read as a row vector |
| `rate_e = (l_e . psi)^2 / (1 + \|\|psi\|\|^2)` | `\|L_e psi\|^2 / <psi, psi>` |
| component of amplitude 1 that neither decays nor emits | a state that does not emit |
| `sum_e l_e l_e^T = diag(gamma)`, decay `gamma_j / 2` | decay generator `(1/2) sum_e L_e^dagger L_e` |
| M7 | probability of no click equals the ratio of squared norms |
| `d_e` | dark counts |
| `kappa * s` | efficiency, or the number of identical emitters |
| products between modes in `rate_e` | interference between amplitudes at a detector |

Interference acts in two places. Within a mode, past arrivals add before squaring, which moves the total rate. Between modes, the products move arrivals from some types to others and cancel in the total, because the columns of `Q` are orthogonal. Light is redistributed in the same way between the two output ports of an interferometer.

Departures that remain (brief numbering): N2 real amplitudes; N3 the jump is additive, where a quantum jump is `psi <- L_e psi`; N7 centered jumps. The kick into `B` depends on the state through the network, which a quantum jump also does, but it is not `L_e psi`. N1 is half removed: the rate is normalized, the state is not rescaled. N4, N5 and N6 are removed.

Brief items that would change: S5 and S6 (replaced by M3, M4), S8 (M7, M8, no quadrature), S11 (P-f), S12 (M10), B6 and pitfall 2 (the ceiling is M9), N4 to N6. S1 to S4, S7, S9's stop gradient, S10, S13 and S14's state `D` carry over.

## 7. Reading in order-book terms

Slow modes are dim. A mode is a trace of recent order flow that fades over its memory. Because the decay is tied to the rate, a mode loses amplitude only by releasing arrivals, so it is a reservoir of arrivals still to come. The normalization limits what one mode holds to roughly `s` arrivals, released over its memory, so its rate is below `kappa * s * gamma_j`.

| Memory | Roughly what it tracks | Largest rate it can carry |
|---|---|---|
| 0.2 ms | the events of one matching-engine action | 10,000 × `s` per second |
| 2 ms | the fastest automated reactions | 1,000 × `s` |
| 20 ms | slower automated reactions | 100 × `s` |
| 2 s | order splitting | 1 × `s` |
| 200 s | an activity regime | 0.01 × `s` |

The ratio between the ceiling and the rate the slowest mode can carry equals the ratio of the memories. A 200 s mode cannot represent ten busy minutes. Raising `s` until it carried the ETH mean of 35 arrivals per second would put the ceiling of a 0.2 ms mode at 35 million per second.

A busy period is rebuilt arrival by arrival. Each arrival kicks the fast modes, the kicks release more arrivals within milliseconds, and those kick again. The network keeps slow states that are not tied to the rate and uses them to set the size of each kick. A busy regime is a larger `n`: moving it from 0.5 to 0.9 takes the mean rate from 2 to 10 times the dark rate. The regime is stored in the network, and the field holds the millisecond echo of each arrival.

The weak point is the pauses. With memories up to 20 ms the field is empty after about 100 ms, and the rate is the dark rate whatever the regime, because the network acts only at arrivals. The model then says that clusters start at the same rate in a quiet hour and in a busy hour and differ only in size. The Fano factor of real ETH counts grows from 60 at 1 s to 1,170 at 50 s, and the model can produce slow variation of that kind only through `n`.

One repair keeps M7 exact: let the network set the dark rate for the coming gap at each arrival, `d_i`, held constant until the next one.

## 8. More than three memories

Extra modes cost almost nothing to compute. What changes depends on where they sit.

| Extra memory | Ceiling | Total rate | Main effect |
|---|---|---|---|
| Faster, such as 0.02 ms | ten times higher | adds only the tightest bursts | few gaps can inform it |
| In between, such as 0.6 ms and 6 ms | unchanged | little | neighbouring exponentials are nearly interchangeable, so amplitudes are poorly identified |
| Slower, such as 0.2 s, 2 s, 20 s | unchanged | 10, 1, 0.1 × `s` per second at most | three effects below |

Slower modes do three things besides carrying a little rate.

- They keep the field alive through pauses, which softens the weak point of section 7.
- They steer the type of the next arrival. The product of modes `j` and `k` in `rate_e` scales with `sqrt(gamma_j * gamma_k)`. A 2 s mode against a 2 ms mode gives about 32 × `s`, far more than the slow mode carries alone. A slow signed mode can shift which types arrive while the fast modes supply the arrivals.
- They act as a brake. Amplitude in a slow mode enlarges `1 + ||psi||^2` and lowers the rate of every other mode for as long as it lasts. The dark counts are unaffected. This gives quiet spells, and also a way to suppress the rate by accident.

Wherever the modes sit: the family of mark distributions gains one dimension per mode (at most `n` in total, since `p(. | t)` depends on `psi` alone, and `n <= K`); each mode adds `K` numbers in `Q`, plus `K` in `A` for a channel mode or `H` in `V` for a background mode; and initial amplitudes should scale as one over the square root of the number of modes to keep `n` of P-e fixed.

A grid of one memory per decade from 0.2 ms to 200 s is seven channel memories. The earlier ETH runs measured cross-to-self ratios on validation of 0.7 to 1.1, 3.7 to 5.6 and 13 to 24 at 2, 20 and 200 s. They used the present rate formula, so they motivate the slow end of the range without confirming it for this model.

## 9. Choices that are not the user's, and open points

- Orthonormal `Q`, which keeps the memories as settings. Free analysers are the alternative.
- The stopped gradient in `abar`, kept from S1. With no separate mark head its original reason (S9) no longer applies.
- Sampling by inversion of M7. Thinning under `lambda(t_i+)` is equivalent by P-d.
- The dark counts carry the baseline, and the constant `b` is dropped.
- The values of `P`, the background memories, `s` and `d_e` at initialization are not set.
- Whether the dark rate is constant or set per gap (section 7).
- The mark family has dimension at most `n` (`n - 1` without dark counts, when only the direction of `psi` matters), far below what the softmax head on 64 numbers reaches. The likelihood cost of this is unknown.
- The ceiling is `kappa * s * (gamma_max + d)` and moves with `s` and `d`. It is no longer chosen through `z_max`.

## 10. Numeric check

`python3 physics_spec/photon_model_check.py` (numpy only; 12 types, 3 channel and 3 background modes, memories 0.02 to 5 s, `s = 40`; the network is replaced by a bounded kick that depends on the type and the state). Output on 2026-11-29:

| Identity | Result |
|---|---|
| `sum_e l_e l_e^T = diag(gamma)` | largest deviation 6e-14 |
| `sum_e rate_e = lambda` | worst relative error 8e-16 |
| M7 against a trapezoid rule, 200 random gaps | worst relative error 1.5e-9 |
| total rate never rises inside a gap | true in all 200 gaps |
| mean rate against `s * d / (1 - n)`, 147,980 arrivals | 36.995 against 37.032 per second, `n = 0.528` |
| ceiling and largest rate seen | 4,017.5 and 167.0 per second |

The check covers the identities. It says nothing about fit to data.

## 11. Notation in the paper (Appendix E)

| Here | Paper |
|---|---|
| `psi = [Z, B]`, `n` modes, `P` background modes | `phi_t = (Z_t, B_t)`, `m = R + R_b` |
| `gamma_j` | `2 omega_j` |
| `l_e`, `Q` | `chi_e`, `U` |
| `d_e`, `d` | `mu_e`, `mu` |
| `s` | `varsigma` |
| `A`, `a_e`, `abar` | `Xi`, `xi_e`, `xi-hat` |
| `N(t)`, `n` (branching ratio) | `S_t`, `nu` |
| `K` types | `\|E\|` |
