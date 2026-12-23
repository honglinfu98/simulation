# Mathematical Claims Check

Every theorem-like claim in the revised manuscript, with assumptions, what it
establishes, and what it does not.

## 1. Global upper bound (Proposition 1, appendix)
**Claim.** For g = o⊙tanh(h_t), z_raw = wᵀg+b, z = z_max − softplus(z_max −
z_raw), λ = ς·softplus(z): λ(t) ≤ λ̄ := ς·softplus(z_max) for every state and
parameter setting.
**Assumptions.** ς > 0 (log-parameterized, so architectural); nothing else.
**Proof.** softplus(x) > 0 ∀x ⇒ z < z_max; softplus increasing ⇒ λ <
ς·softplus(z_max). Complete and elementary.
**Establishes.** Globally bounded conditional intensity; exact dominating
rate for Ogata thinning.
**Does not establish.** Stationarity, ergodicity, mixing, bounded latent
states, realistic long-run behavior, control-theoretic stability.
**Manuscript status.** Stated with exactly this scope; "stable" is defined in
the introduction as rate-bounded + finite-time non-explosive.

## 2. Finite-time non-explosion / Poisson stochastic domination
**Claim.** With λ ≤ λ̄, the event count N(T) on any finite horizon is
stochastically dominated by Poisson(λ̄T); the process is non-explosive on
[0,T].
**Assumptions.** Bounded conditional intensity (from 1); thinning
construction of the point process.
**Derivation.** Construct by thinning a homogeneous Poisson process at λ̄
(Lewis–Shedler/Ogata); thinning removes points, so N(T) ≤ N_Poisson(T)
pathwise on the coupling; Λ(T) ≤ λ̄T < ∞ excludes explosion.
**Replaced wording.** "The worst the roll-out can ever do is behave like a
homogeneous Poisson process" → "the event count is stochastically dominated
by a homogeneous Poisson count with mean λ̄T".

## 3. Parameter-dependent lower bound (floor) — Proposition 2, appendix
**Claim (old, removed).** "Floor of exactly zero"; "z_raw → −∞"; "unit
log-intensity gradient however quiet the market gets."
**Correction.** g ∈ (−1,1)^H ⇒ b−‖w‖₁ < z_raw < b+‖w‖₁ for fixed trained
parameters. Hence λ ≥ ς·softplus(z_max − softplus(z_max − b + ‖w‖₁)) > 0: a
strictly positive parameter-dependent floor, typically numerically
negligible but never exactly zero. The unit-gradient statement is an
asymptotic (∂z/∂z_raw = σ(z_max−z_raw) → 1 for z_raw ≪ z_max); the bounded-g
architecture cannot reach the z_raw → −∞ regime for fixed parameters.
**Manuscript status.** "One-sided cap" bullet now says the derivative
"approaches one" well below the cap and that the floor is strictly positive
(Proposition 2 in the appendix derives it).

## 4. Pre-cap computable bound (novelty correction)
**Claim.** Even without the softmin cap, |z_raw − b| < ‖w‖₁ gives a
computable post-training ceiling ς·softplus(b+‖w‖₁).
**Consequence for novelty.** The manuscript no longer claims the parent has
"no computable upper bound." The cap's stated advantages: user-chosen
ceiling, independent of trained magnitudes of w and b, invariant under
training, exact thinning rate, vanishing gain near the cap.
**Note.** The published S2P2 head reads an *unnormalized* residual stream
through ScaledSoftplus (asymptotically linear), so it carries no comparable
practical ceiling; our S2P2-U reads a LayerNorm'd h_t, which yields a loose
parameter-dependent bound — loose enough that closed-loop drift still
occurs empirically. Background states the architecture facts; no
baseline-by-baseline unboundedness claim remains ("the baseline heads expose
no closed-form dominating rate" is about the implementations' samplers).

## 5. Rate neutrality of the mark head
**Claim.** λ_e(t) = λ(t)p(e|t) with softmax p ⇒ Σ_e λ_e(t) = λ(t) exactly.
**Scope (as now stated).** Instantaneous, at a fixed hidden state. The
manuscript now adds: (i) mark gradients still train the shared backbone
(only head-specific parameters separate); (ii) in closed loop, changed mark
distributions change sampled marks, future states, and future total rates
(the ceiling holds; the realized mean rate can shift; recalibration may be
needed); (iii) constant κ preserves conditional type ratios at a fixed
history, not marginal mark frequencies of a new roll-out.
**Removed.** "timing terms train only the bounded rate head and the mark
term trains only the soft-max head" (false for the shared backbone).

## 6. Calibration monotonicity
**Claim (old).** "The free-running rate is monotone in ς."
**Status.** Unproven; closed-loop feedback makes global monotonicity in κ
non-obvious, and duplicate-κ probes show large stochastic spread.
**Corrected.** "We do not prove it monotone, but it was monotone over every
successful bracket in our experiments." Bisection protocol (bracketing,
tolerances, failure semantics) fully specified in appendix B.
**Also.** "verified, exact post-hoc rate calibration" → "empirically
verified mean-rate calibration within a 15% tolerance"; "at any prescribed
mean rate" → "at the target rates examined"; "certificate" reserved for the
architectural intensity bound only; "critical-point signature" → "high
rescaling sensitivity consistent with near-critical behavior";
"no constant rescaling exists" → "the specified procedure found no
multiplier satisfying the verification criterion."

## 7. Complexity of carried-state simulation
**Claim.** State update per event is O(1) in history length (state-space
recursion carrying packed state), mathematically equivalent to encoding the
full history from the seed.
**Status.** Correct as an exact algebraic identity for the linear ZOH
recursion (deterministic given the same inputs); "identical" replaced by
"equivalent up to floating-point evaluation order" for the scan
implementation, with the 2×10⁻⁴ observed discrepancy quoted as an empirical
check, not a theorem.

## 8. Complexity of thinning
**Claim (old).** "Simulates in O(1) per event."
**Corrected.** Each state update and each thinning proposal is O(1) in
history length; the expected number of proposals per accepted event is
λ̄/λ (≈1/0.54 ≈ 1.9 measured on ETH), so per-accepted-event cost depends on
the acceptance probability, not only on history length.

## 9. g→0 ⇒ λ ≈ ς·ln2 (initialization identity)
**Claim.** At initialization with b=0 and z_max ≫ 0: z_raw=0, z = z_max −
softplus(z_max) ≈ 0, λ ≈ ς·softplus(0) = ς·ln2.
**Assumptions now stated.** b initialized to zero (verified in code:
rate-head bias zero-init) and z_max sufficiently large (z_max=6 gives
softplus(6)≈6.0025, error <0.3%). Presented as an initialization property,
not an automatic identity.

## Addendum, 2026-11-19: interference-channel model (Methods 3.3–3.4)

Methods now describes SS2P2 with the interference channel (z_raw = wᵀg + b +
q_t, q_t = ‖Z_t‖², z_max = 14). Changes to the claims above, and one new claim.

**Item 1 (Proposition 1).** Statement extended to every value of q_t and every
amplitude table Ξ. The proof is unchanged, because it never uses the form of
z_raw. Code check: `tests/test_ss2p2i.py::test_ceiling_and_floor` (amplitudes
multiplied by 10⁴; the rate stays finite and below the ceiling).

**Items 3–4 (Proposition 2).** The floor needs q_t ≥ 0 in addition to
g ∈ (−1,1)^H and is otherwise unchanged. The pre-cap ceiling
ς·softplus(b+‖w‖₁) of item 4 no longer exists: q_t is finite for every finite
history but unbounded over histories, so the cap is the only ceiling. The
"Bounded input" bullet in Methods is replaced by "Positive floor, and no
ceiling but the cap".

**Item 6 (calibration monotonicity).** "Monotone over every successful
bracket" held for the z_max = 6 checkpoints only. The z_max = 14 ladders on
ETH are not monotone (full seeds 2 and 3), so the sentence is removed from the
appendix and Methods now says the bounds guarantee a bracket and a finite
rate, not a smooth or monotone response.

**Item 8 (thinning cost).** With z_max = 14 the expected number of proposals
per accepted event is about softplus(14)/ln 2 ≈ 20 at the neutral rate;
measured acceptance on the ETH roll-outs is 0.054–0.070 (14–18 proposals per
event), against 0.54 at z_max = 6.

**Item 9 (initialization identity).** At z_max = 14, z = 14 − softplus(14) ≈
−8×10⁻⁷, so λ = ς·ln 2 to better than 10⁻⁶ relative at initialization.

## 10. Mean-neutral interference (Proposition 3, appendix)
**Claim.** With arrivals of intensity κλ and types drawn from the model's own
p(·|t): E[I_t] = 0 and E[q_t] = E[D_t] = Σ_r E∫₀ᵗ e^{−2ω_r(t−u)} v_r(u) κλ(u) du
≤ κλ̄ Σ_r (max_e ξ_{e,r} − min_e ξ_{e,r})²/(8ω_r), where v_r is the variance of
ξ_{e,r} under p(·|u).
**Assumptions.** Types are sampled from the mark head (true in simulation);
jumps are centered by the same mark head (Eq. 1); bounded intensity
(Proposition 1), which gives integrability.
**Proof.** Each jump has zero conditional mean given the history and its own
arrival time, so every pair product in I_t has zero mean; the count is
Poisson-dominated and the jumps are bounded, so the double sum is integrable.
The sum of J² over arrivals has the same mean as the integral of its
conditional mean against the intensity. The bound is Popoviciu's inequality,
then λ ≤ λ̄, then ∫e^{−2ωs}ds ≤ 1/(2ω).
**Establishes.** The cross terms do not change the mean of the channel term;
the self-term twin has the same mean pre-activation term.
**Does not establish.** Anything about the rate itself (the head is
nonlinear), about variances, or about real data. Under teacher forcing the
jumps are centered by a mark head that may be miscalibrated, and the cross
term then has a non-zero mean.
**Numerical status.** In the model's own samples the measured cross/self
ratios are near zero (ETH full seed 1 roll-outs: 0.05, 0.23, 0.13 and 0.02,
−0.02, −0.20 for the 2, 20 and 200 s channels; unit test
`test_exact_thinning_matches_likelihood`). On the real ETH validation split
at epoch 12 they are 0.66–1.06, 3.7–5.6 and 13–24 (three seeds), so the
proposition does not transfer to real data for the slow channels. Methods and
remark (ii) after the proposition say so.

## Addendum, 2026-11-29: photon-counting variant (Appendix E)

Appendix E specifies a variant of the rate that has not been trained. Its two
propositions are identities of the specified model. Design record:
`physics_spec/photon_counting_model.md`.

## 11. Exact compensator, ceiling and monotone rate (Proposition 4, Appendix E)
**Claim.** For φ_j(t_i+u) = φ_j(t_i⁺)e^{−ω_j u} and λ = κς[Σ_j 2ω_j φ_j²/(1+‖φ‖²) + μ]:
(i) ∫ over a gap of λ = κς[log((1+‖φ(t_i⁺)‖²)/(1+‖φ(t_{i+1}⁻)‖²)) + μΔ];
(ii) λ < κς(2ω_max + μ); (iii) λ is non-increasing inside a gap.
**Assumptions.** U has orthonormal columns, so Σ_e χ_eχ_eᵀ = diag(2ω) and the
type rates sum to the stated total; fixed decay rates; nothing jumps inside a
gap.
**Proof.** d‖φ‖²/du = −Σ_j 2ω_j φ_j², so the field part of λ is
−κς d/du log(1+‖φ‖²). (ii) from Σ_j 2ω_j φ_j² ≤ 2ω_max‖φ‖² < 2ω_max(1+‖φ‖²).
(iii) from d/du [S₁/(1+S₀)] = (S₁² − S₂(1+S₀))/(1+S₀)² and S₁² ≤ S₂S₀
(Cauchy–Schwarz), with S_k = Σ_j (2ω_j)^k φ_j(t_i⁺)² e^{−2ω_j u}.
**Establishes.** A likelihood without quadrature; an exact global ceiling;
exact thinning under the rate just after the last arrival; sampling by
inversion.
**Does not establish.** Stationarity or realism. The ceiling depends on ς, on
the learned dark rates and on the fastest memory, so it is not a fixed setting
as z_max is.
**Numerical status.** `physics_spec/photon_model_check.py` (toy instance, 12
types, 6 coordinates): type rates sum to the total to 8e-16 relative; (i)
against a trapezoid rule over 200 random gaps to 1.5e-9 relative; (iii) held
in all 200 gaps.

## 12. Mean rate (Proposition 5, Appendix E)
**Claim.** With S_t = κς log(1+‖φ_t‖²) and ν the mean jump of S per arrival,
a stationary process with E[S_t] < ∞ has ν < 1 and E[λ] = κςμ/(1−ν).
**Assumptions.** Stationarity (assumed, not shown); E[S_t] finite; ν defined
as E[Σ_{t_i≤T} ΔS_i]/E[N(T)]; E[N(T)] = T·E[λ].
**Proof.** S falls at rate λ − κςμ between arrivals (item 11), so
S_T − S_0 = −∫₀ᵀ(λ − κςμ)dt + Σ ΔS_i; take expectations.
**Establishes.** A relation between the mean rate, the dark rate and ν, of the
Hawkes form μ/(1−n).
**Does not establish.** That a stationary regime exists, or any value of ν for
a trained model. The remark that a centered jump adds κς·E‖J‖² to S holds only
while ‖φ‖² ≪ 1 and under the model's own marks.
**Numerical status.** Same script: 147,980 simulated arrivals, mean rate
36.995 ev/s against 37.032 from the formula (ν = 0.528, dark rate 17.463
ev/s).
