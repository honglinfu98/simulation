1. WASH TRADING!!!!!!!!!!
2. OFF DIAGONAL OF THE MATRIX MEANS INTERFERENCE
3. We modify the state space model so that the model can be more expressive
 and take on longer period. 
---------------------------------------------------------------------------
## 2. Off-diagonal = interference  (explored 2026-11-02)

### The right level for the analogy
Interference needs (i) contributions with a sign/phase and (ii) a detector
nonlinear in their sum.  A linear Hawkes with nonneg kernels is the INCOHERENT
case: intensities add, and by Perron-Frobenius the dominant eigenvalue of the
branching matrix G only grows when off-diagonal mass is added.  So in the TOTAL
rate, off-diagonals can never interfere destructively.  The naive reading
"cross-excitation = cancellation" is wrong.

It becomes exact in the eigenbasis.  Off-diagonals HYBRIDIZE the per-type chains
and split the degenerate per-type branching level (coupled oscillators / level
splitting).  Symmetric 2-type case, self a, cross b:

    mode    eigvec    branching    owns
    bright  (1, 1)    a + b        total activity, Fano, vol clustering
    dark    (1,-1)    a - b        imbalance, price change, mean reversion

The dark mode is destructive interference in the ordinary sense.  If b > a the
dark eigenvalue is NEGATIVE with all-positive kernels and the imbalance count is
sub-Poisson.  This is Bacry-Delattre-Hoffmann-Muzy 2013 (microstructure noise
from mutually exciting up/down jumps; signature plot falls with lag): the
canonical published instance of the idea.

### Numeric check (2-type exp Hawkes, mean total rate pinned, 50 s buckets)
    a    b     n_bright  n_dark   Fano_tot   Fano_imb
    0.6  0.0   0.60      0.60     6.9        6.5
    0.3  0.3   0.60      0.00     6.0        1.1
    0.3  0.65  0.95     -0.35     272        0.60      (theory 400 / 0.55)
One matrix -> bursty activity AND mean-reverting price.  50 s has not reached
the asymptote, same as the real Fano curves.

Formulas: long-run count covariance Sigma = (I-G)^-1 diag(m) (I-G)^-T with
m = (I-G)^-1 mu.  For an observable e:  Fano_e = e^T Sigma e / e^T m.  Symmetric
G, e an eigenvector with eigenvalue n_e  =>  Fano_e = 1/(1-n_e)^2.

### Why it matters here
* The Fano gap is a BRIGHT-MODE statement.  Total dispersion is set by the
  Perron root, not by any diagonal.  Real bursts are market-wide, so the Perron
  eigenvector should be ~uniform over the 62 types and the root can sit at 0.97
  while individual self-excitations are modest.  A model that cannot form a
  collective mode must push EVERY diagonal to 0.97, which the likelihood never
  does.
* Explains the per-type tower result (commit 269fc66).  T is initialised at
  identity and the off-diagonal "paid for by the likelihood" -- but the
  likelihood is flat in n near criticality (fano_gap.tex), hence flat in the
  bright eigenvalue.  Towers stay at n_collective ~ n_type (small) and
  under-disperse: Fano@50s 0.04-0.23 is what this predicts.  Spectral
  normalisation of T did nothing because it rescales ALL modes uniformly
  instead of lifting the bright one.
* Reinterprets LGM.  Pinning scalar n = pinning the bright mode in closed form;
  the rate-neutral softmax mark head is then free to learn the dark modes.  The
  two-valve design IS a bright/dark decomposition.
* Natural generalisation:  T = n * v w^T + T_perp  -- Perron part pinned to the
  measured n, only the residual learned.  Keeps the certificate exact and gives
  dark modes a place inside the RATE, which LGM's simplex head forbids.

### A second, literal interference inside S2P2
Tower modes are complex: Lambda = -exp(nu) + i*theta.  A type-j kick adds
E_p alpha_j to mode p, which rotates at theta.  Two events dt apart superpose
with relative phase theta*dt BEFORE the softmin head reads them out:
amplitude-level interference with a nonlinear detector.  The off-diagonal of T
decides whether j and k can inject into the same tower's modes at all.
"Post-event intensity sits at the ceiling in every burst" (fano_gap.tex) is the
detector CLIPPING: the cap turns constructive superposition into
sub-additivity -- exactly the negative injection response measured
(-8.7 .. +0.2 events).

### Cheap tests with existing tooling
1. Eigen-spectrum of the Kirchner binned-count G-hat on SOL/BTC/ETH:
   Perron root vs largest diagonal; uniformity of Perron eigenvector; number
   of negative and complex eigenvalues (complex = type cycles, e.g.
   bid add -> ask trade -> bid cancel, with a phase per generation).
2. Two-slit probe on trained towers: inject j at t and k at t+dt, integrate
   response, subtract the two single-event responses, plot remainder vs dt.
   Linear Hawkes: 0.  Oscillatory modes: fringes at period 2pi/theta.
   Cap: negative remainder growing with intensity.
3. Project up-move / down-move types onto (1,1) and (1,-1) in G-hat; a
   negative dark eigenvalue confirms mean reversion is carried by
   cross-excitation, not by the mark head.

### Wording for the paper
"Interference" only for signed observables and the complex-mode state;
"hybridization" / "collective mode" for the bright-mode story, so a referee
cannot object that positive kernels cannot cancel.

Scratch script: twomode.py (2-type Ogata sim) in the session scratchpad.
