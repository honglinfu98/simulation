# mimic2 with centred jumps: the model for order-book events

###### tags: `mimic2` `point process` `order book`

Status on 2026-12-03. This note states the centred variant of mimic2 as it is implemented in `volume_set_mtpp/models/mimic2_decoder.py` with `bg_centre=True` (rule M6c, option `--mimic2-bg-centre`) and `reference=True` (rule M3h, option `--mimic2-reference`). On 2026-12-03 the type rates (3) were changed: each type now reads the field together with a reference amplitude $\beta_e$. This is the model for experiments from that date on. Later on the same day the state after an arrival was changed as well: the click of homodyne counting, equation (6a) of section 5, now acts on the field before the centred jumps are added (rule M6h, on whenever `--mimic2-reference` is given, off with `--mimic2-no-backaction`). The model with all three rules, centred jumps (7a), the reference amplitude (3) and the click (6a), has the name **mimic3** since 2026-12-03. In the code it is `train.py --decoder-type mimic3`, which is the mimic2 decoder with `--mimic2-bg-centre --mimic2-reference`; a stored configuration keeps `decoder_type: mimic2` with the three options on and adds `model_name: mimic3`. The name mimic2 remains for the decoder and for the centred model with dark counts. The checkpoints of `experiments/mimic2_centred_7d` (Coinbase BTC, ETH and SOL book-rule events) were trained with the earlier rate, equation (3′) in section 4a, and without (6a). The first cluster run of mimic3 was submitted on 2026-12-03 in the same setting (`experiments/mimic3_7d`, entry point `scripts/run_mimic3.sh`), to be compared with `experiments/mimic2_centred_7d_sfv2`. The uncentred model is described in `photon_counting_model.md`; it differs in equation (7) and has the rate (3′).

[TOC]

## 1. The data: an order book as a marked point process

The book-rule construction turns the order-book feed into a stream of events

$$
\{(t_i, e_i)\}_{i \ge 1}, \qquad t_1 < t_2 < \dots, \qquad e_i \in \mathcal{E}, \quad |\mathcal{E}| = K = 68 .
$$

- $t_i$ is the exchange timestamp of arrival $i$ (resolution 1 µs).
- $e_i$ is its type: a limit order (LO), cancellation (CO), market order (MO) or inside-spread order (IS), on the bid or ask side, at a given price level.
- $\mathcal{H}_{t}$ denotes the history of all arrivals strictly before $t$.

The model specifies one conditional rate per type, $\lambda_e(t \mid \mathcal{H}_t)$. Their sum $\lambda(t) = \sum_e \lambda_e(t)$ is the rate of arrivals of any type, and $p(e \mid t) = \lambda_e(t)/\lambda(t)$ is the probability that the next arrival, if it comes at $t$, has type $e$.

## 2. State: a field of decaying modes

The state is a real vector with $n = R + P$ components, called the field:

$$
\psi(t) = \big(Z_1(t), \dots, Z_R(t),\; B_1(t), \dots, B_P(t)\big) \in \mathbb{R}^{n}.
$$

- $Z$ are the **channel modes**. They are driven by the type of each arrival through a learned table $a_{e,r}$ (one number per type and mode). The table is trained with the rest of the model, and its entries are the same at every arrival: they do not depend on the history or on the state of the book.
- $B$ are the **background modes**. They are driven by the type of each arrival through a learned table $c_{e,p}$ of the same kind, multiplied by a size that a neural network (the SS2P2 backbone) sets anew at each arrival from the history.

Each mode $j$ has a fixed memory $\tau_j$, with $\omega_j = 1/\tau_j$ and $\gamma_j = 2\omega_j$. In the experiments $R = P = 9$ and both groups use

$$
\tau \in \{10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}\ \text{s}.
$$

A mode is a trace of recent order flow that fades over its memory. The squared norm $\|\psi(t)\|^2 = \sum_j \psi_j(t)^2$ is called the energy of the field.

## 3. Between arrivals

Nothing but decay happens between two arrivals. For $0 \le u < t_{i+1} - t_i$,

$$
\psi_j(t_i + u) = \psi_j(t_i^{+})\, e^{-\omega_j u}. \tag{1}
$$

$\psi(t_i^{+})$ is the field just after arrival $i$ and $\psi(t_i^{-})$ the field just before it.

## 4. Rates and marks

Each type $e$ reads the field through its own analyser vector $\ell_e \in \mathbb{R}^n$:

$$
\ell_e = \big(Q_{e1}\sqrt{\gamma_1}, \dots, Q_{en}\sqrt{\gamma_n}\big), \qquad Q \in \mathbb{R}^{K \times n},\quad Q^{\top} Q = I_n . \tag{2}
$$

Each type also carries a learned reference amplitude $\beta_e \in \mathbb{R}$ (either sign), and the reference amplitudes satisfy one condition:

$$
\sum_{e} \beta_e\, \ell_e = 0 \qquad \big(\text{equivalently } Q^{\top}\beta = 0\big). \tag{2a}
$$

The rate of type $e$ is the squared amplitude of the field superposed on the reference, normalised:

$$
\boxed{\;\lambda_e(t) = \kappa\, s \left[ \frac{\big(\ell_e \cdot \psi(t)\big)^2 + 2\,\beta_e\, \ell_e \cdot \psi(t)}{1 + \|\psi(t)\|^2} + \beta_e^2 \right]\;} \tag{3}
$$

- $s > 0$ is a learned gain.
- $\beta_e^2$ is the rate of type $e$ when the field is empty, with $d = \sum_e \beta_e^2 = \|\beta\|^2$. It produces arrivals that no earlier arrival triggered, and it takes the place of the dark rate $d_e$ of the earlier rule (3′).
- The middle term is linear in the field. It raises the rate of a type when $\ell_e \cdot \psi$ has the sign of $\beta_e$ and lowers it otherwise.
- $\kappa$ is a multiplier that is 1 in training and is calibrated on the validation day for simulation.

The bracket equals $\big[(\ell_e \cdot \psi + \beta_e)^2 + \beta_e^2 \|\psi\|^2\big] / \big(1 + \|\psi\|^2\big)$, a sum of squares, so every rate is non-negative. The code computes it in this form and adds a numerical floor of $10^{-12}$ inside the bracket.

Because the columns of $Q$ are orthonormal, $\sum_e \ell_e \ell_e^{\top} = \mathrm{diag}(\gamma)$. Because of (2a), the linear terms cancel in the sum over types. The type rates therefore sum to

$$
\lambda(t) = \sum_{e} \lambda_e(t) = \kappa\, s \left[ \frac{\sum_j \gamma_j\, \psi_j(t)^2}{1 + \|\psi(t)\|^2} + d \right], \qquad d = \|\beta\|^2, \tag{4}
$$

$$
p(e \mid t) = \frac{\lambda_e(t)}{\lambda(t)} . \tag{5}
$$

There is no separate mark head: the type distribution is read from the same field as the total rate. Two kinds of products move probability between types and cancel in the total: products of two modes inside $(\ell_e \cdot \psi)^2$, and products of a mode with the reference, $2\beta_e\, \ell_e \cdot \psi$. The first kind does not change when $\psi$ changes sign. The second kind does, so the type distribution depends on the sign of the field while the total rate (4) does not.

## 4a. Why the reference amplitude, and the earlier rate

Until 2026-12-03 the rate was a normalised squared amplitude plus a constant, with learned dark rates $d_e > 0$:

$$
\lambda_e(t) = \kappa\, s \left[ \frac{\big(\ell_e \cdot \psi(t)\big)^2}{1 + \|\psi(t)\|^2} + d_e \right]. \tag{3′}
$$

A centred mode (section 6) that holds many arrivals within its memory stores a signed excess: more bid-side price moves than expected, or fewer. A square reads the size of that excess and not its sign. In the rollouts of the nine checkpoints trained with (3′), the direction of a price-moving event was forgotten within about 0.1 s, against 30 to 100 s in the real streams, and the autocorrelation of the signed flow at lags of 1 to 10 s (fact F1) was at its noise floor (0.006 to 0.007 against 0.086 to 0.125 real).

**Correspondence with photon counting.** Write $\Psi = (1, \psi)$, where the component of amplitude 1 neither decays nor emits, and let $L_e = |0\rangle\langle \ell_e|$ be the jump operator of detector channel $e$ (section 6 of `photon_counting_model.md`). Rule (3′) is $\|L_e \Psi\|^2 / \langle \Psi, \Psi \rangle$ plus dark counts. Rule (3) is

$$
\lambda_e = \kappa\, s\, \frac{\big\|(L_e + \beta_e)\,\Psi\big\|^2}{\langle \Psi, \Psi \rangle},
$$

the rate of the same monitored system when a reference amplitude is superposed on the field before each detector (homodyne detection). Under (2a):

| Property | With the reference amplitude |
|---|---|
| evolution between arrivals | unchanged: every mode decays at $\omega_j$, equation (1); the whole vector loses norm uniformly at rate $\|\beta\|^2$, which is the term $d$ of (11) |
| master equation of the monitored system | the same for $(L_e)$ and $(L_e + \beta_e)$, with no added Hamiltonian |
| total rate, compensator, ceiling, thinning bound | (4), (11), (13) as written, with $d = \|\beta\|^2$ |
| mean-rate law | (15) with $d = \|\beta\|^2$ |
| state after a click of detector $e$ | $\Psi \leftarrow (L_e + \beta_e)\Psi$, which is (6a) of section 5; without a reference it is $L_e \Psi$, the emitter left empty |
| centred jumps | (6), (7), (9) with $p_i$ from the new (5), added to the field after the click |

The condition (2a) says that $\beta$ lies in the orthogonal complement of the columns of $Q$. Complete $Q$ to an orthogonal $K \times K$ matrix $(Q \mid Q_\perp)$, the map of a lossless network with $K$ inputs and $K$ outputs. The field enters through $n$ of the inputs, and $\beta = Q_\perp \alpha$ is what the detectors receive from amplitudes $\alpha$ sent into the other $K - n$ inputs, with $\|\beta\|^2 = \|\alpha\|^2$. With two detectors and one mode this is the beam splitter of balanced homodyne detection. The total rate (4) is then the sum of the photocurrents and the type distribution (5) carries their differences.

Without (2a) the type rates do not sum to (4), and the evolution between arrivals gains a term that moves the amplitude-1 component, so (1), (11) and the thinning bound fail as written. The condition is therefore part of the rule. In the code $\beta$ is the part of a free vector $r \in \mathbb{R}^K$ orthogonal to the columns of $Q$, $\beta = u\,(r - Q Q^{\top} r)$ with a fixed unit $u$ (section 9), so (2a) holds by construction. The rates do not change when $\beta_e$ and $\ell_e$ change sign together, so the sign of a single $\beta_e$ carries no meaning of its own.

**What changes in meaning.**

- The dark counts are the counts of the reference alone, $d_e = \beta_e^2$. There is no separate dark-rate parameter.
- A single type has no fixed floor. Where $\ell_e \cdot \psi = -\beta_e$ its rate falls to $\kappa s\, \beta_e^2 \|\psi\|^2 / (1 + \|\psi\|^2)$. The total rate keeps its floor $\kappa s d$.
- The split of arrivals into a dark part and a field part holds for the total (4) only. The linear term of one type can be negative.

**Checks (2026-12-03).** Numerical, toy sizes of `photon_model_check.py`: type rates sum to (4), worst relative error $10^{-15}$; rate equals $\|(L_e + \beta_e)\Psi\|^2 / \langle\Psi,\Psi\rangle$, $10^{-15}$; generator between arrivals, largest deviation $2 \times 10^{-14}$; master equations equal, $10^{-14}$; (11) against a trapezoid rule, $1.6 \times 10^{-9}$; total rate never rises inside a gap; simulated mean rate 24.73 against 25.01 per second from (15). In the code: `tests/test_mimic2.py`, `test_reference_amplitude` and `test_reference_amplitude_in_the_sampler`.

**Short training check (2026-12-03, CPU, not the experiment recipe).** Independent windows of 512 arrivals with a cold field, 16 windows per step, AdamW with learning rate $2 \times 10^{-3}$, BTC 8 Oct for training and 9 Oct for scoring, the same windows and seed for both rules. Test loss per arrival, split into its timing and type parts:

| steps | rule | total | timing | type | arrivals whose type had $p < 10^{-4}$ |
|---|---|---|---|---|---|
| 1000 | (3′) | $-0.389$ | $-4.012$ | $3.623$ | 0.06% |
| 1000 | (3) | $-0.023$ | $-3.772$ | $3.749$ | 0.34% |
| 3000 | (3′) | $-0.472$ | $-4.109$ | $3.637$ | 0.11% |
| 3000 | (3) | $-0.253$ | $-3.903$ | $3.650$ | 0.37% |

The loss and its gradients stayed finite and (2a) held to $10^{-14}$ throughout. Rule (3) was behind by 0.37 nats per arrival at 1000 steps and by 0.22 at 3000, by then almost all in the timing part. At 1000 steps the direction of a price-moving arrival was predicted better under (3): 0.120 against 0.098 nats per price-moving arrival over a constant mix. At 1000 steps under (3), 15% of the test arrivals had their type in the zone $-3 < \ell_e \cdot \psi / \beta_e < -0.5$, where the field cancels the reference, with a type loss of 5.3 to 5.9 nats against 3.0 to 3.6 outside it, and the field held a mean energy of 1.5 against 0.014 under (3′). A variant with a separate learned dark rate per type added to (3), tested outside the repository, reached $-0.307$ at 1000 steps (timing $-3.931$, type $3.625$). None of this replaces a run with the experiment recipe.

**The click (6a): checks and a short training check (2026-12-03, CPU, not the experiment recipe).** In the code (`tests/test_mimic2.py`, `test_click_rule` and `test_click_rule_in_the_sampler`): the factor equals the operator form $(L_e + \beta_e)\Psi$; one short step of the trajectory rule (decay without a click, click rates, state after a click) averages to the master equation of the emitter with the operators $L_e$, to second order in the step, and the rule with the field left in place does not; the parallel computation equals a plain loop; rollouts scored by the likelihood give unit-exponential compensators. Training in the setting of the table above (same windows and seed, 1000 steps), without and with the click:

| at 1000 steps | field left in place | with the click (6a) |
|---|---|---|
| test loss per arrival | $-0.023$ | $+0.027$ |
| timing part / type part | $-3.772$ / $3.749$ | $-3.724$ / $3.751$ |
| direction of a price-moving arrival, nats over a constant mix | $0.120$ | $0.068$ |
| rate of the reference $s\|\beta\|^2$ | 17.7 per second | 23.5 per second |
| field energy at arrivals, median | 0.55 | 0.16 |
| share of typed arrivals with $f < 0$ / $\lvert f \rvert < 0.5$ / $\lvert f \rvert > 2$ | | 0.23 / 0.50 / 0.07 |
| mean of $\log \lvert f \rvert$ per typed arrival | | $-0.82$ |
| stored arrivals per arrival (14a): click / jumps | | $-127$ / $+129$ |

The loss and its gradients stayed finite. The mean of $\log \lvert f \rvert$ says that an arrival multiplies every mode by 0.44 in the geometric mean, so what a mode held before is down to about $3 \times 10^{-4}$ of its size after ten arrivals, whatever the memory of the mode, and the sign of the field is reversed at 23% of arrivals. At the start of training that mean was $-0.12$; the fit moved towards a weaker reference relative to the field. The mean field energy with the click was 551 against a median of 0.16, the mark of rare arrivals close to $r = -1$. None of this replaces a run with the experiment recipe.

**Evidence that a signed readout recovers the direction (offline, 2026-12-03, no model trained with (3)).** On a state of centred signed flow at six memories from 1 ms to 100 s, fitted on 8 to 12 Oct and scored on 14 Oct, the gain in nats per price-moving event over a constant mix was $-0.016$ / $-0.007$ / $-0.002$ (BTC / ETH / SOL) for a squared readout and $0.240$ / $0.161$ / $0.261$ for a readout with a reference amplitude. Run free on the real arrival times of the test day, the reference readout gave F1 of $0.049$ / $0.083$ / $0.054$ against $0.086$ / $0.125$ / $0.086$ real and $0.003$ / $0.003$ / $0.002$ for the squared readout. These fits used free analysers and no condition (2a).

## 5. At an arrival: the click, then centred jumps in every mode

Let arrival $i$ have type $e_i$, and let $p_i(e) = p(e \mid t_i^{-})$ be the model's own type distribution just before it, computed from $\psi(t_i^{-})$ by (5). Two things happen in this order: the click changes the field, and the jumps are added to the result. $\psi(t_i^{c})$ denotes the field after the click and before the jumps.

**The click.** Rule (3) is the click rate of detector $e$ in homodyne counting with a finite reference, $\|(L_e + \beta_e)\Psi\|^2 / \langle\Psi,\Psi\rangle$ with $\Psi = (1, \psi)$ and $L_e = |0\rangle\langle\ell_e|$ (section 4a). The same equations give the state after that click, $\Psi \leftarrow (L_e + \beta_e)\Psi = \big(\ell_e \cdot \psi + \beta_e,\ \beta_e\, \psi\big)$. Divided by its first component, so that the component that does not decay is 1 again, this is

$$
\boxed{\;\psi(t_i^{c}) = f_i\, \psi(t_i^{-}), \qquad f_i = \frac{\beta_{e_i}}{\beta_{e_i} + \ell_{e_i} \cdot \psi(t_i^{-})} = \frac{1}{1 + r_i}, \qquad r_i = \frac{\ell_{e_i} \cdot \psi(t_i^{-})}{\beta_{e_i}}\;} \tag{6a}
$$

$r_i$ is the field amplitude at the detector that clicked, in units of its reference amplitude. One number $f_i$ multiplies every mode.

| $r_i$ | $f_i$ | what the click does to the field |
|---|---|---|
| $r_i > 0$: the field adds to the reference at this detector | $0 < f_i < 1$ | shrinks it |
| $-1 < r_i < 0$: the field works against the reference | $f_i > 1$ | enlarges it |
| $r_i < -1$: beyond the cancellation | $f_i < 0$ | reverses the sign of every mode |
| $\lvert r_i \rvert \gg 1$: weak reference | $f_i \approx 1 / r_i$ | nearly empties it, as a click without a reference does |
| $\lvert r_i \rvert \ll 1$: strong reference | $f_i \approx 1 - r_i$ | a small correction |

An arrival without a scored type leaves the field in place ($f_i = 1$), because its detector is not known. At $r_i = -1$ the first component of the state is zero and $\psi$ has no finite value; the code floors $\lvert 1 + r_i \rvert$ at $10^{-6}$, so $\lvert f_i \rvert \le 10^{6}$.

**Channel modes.** With a learned table $a_{e,r}$ ($e \in \mathcal{E}$, $r = 1..R$),

$$
Z_r(t_i^{+}) = Z_r(t_i^{c}) + a_{e_i, r} - \bar a_r(t_i), \qquad \bar a_r(t_i) = \sum_{e} p_i(e)\, a_{e,r} . \tag{6}
$$

**Background modes.** With a learned table $c_{e,p}$ ($p = 1..P$) and a kick size $b_p(t_i)$ set by the backbone,

$$
\boxed{\;B_p(t_i^{+}) = B_p(t_i^{c}) + \big(c_{e_i, p} - \bar c_p(t_i)\big)\, b_p(t_i), \qquad \bar c_p(t_i) = \sum_{e} p_i(e)\, c_{e,p}\;} \tag{7}
$$

$$
b(t_i) = \beta \odot V g(t_i^{-}), \qquad g(t) = \sigma\big(W_o\, u(t) + b_o\big) \odot \tanh u(t) . \tag{8}
$$

- $u(t) \in \mathbb{R}^{H}$ is the output of the SS2P2 backbone, a stack of linear state-space layers that reads the whole history $\mathcal{H}_t$. It is evaluated at the left limit $t_i^{-}$, so it does not yet know $e_i$.
- $V \in \mathbb{R}^{P \times H}$ is learned and $\beta \in \mathbb{R}^P$ is a fixed scale.
- The gradient is not passed through $p_i$ in $\bar a$ and $\bar c$.

Both jump rules have the same form: gain times the surprise in the type,

$$
\Delta\psi(t_i) = G(t_i)\,\big(\mathbf{1}_{e_i} - p_i\big), \qquad G = \begin{pmatrix} a^{\top} \\ \mathrm{diag}(b(t_i))\, c^{\top} \end{pmatrix} \in \mathbb{R}^{n \times K},
$$

where $\mathbf{1}_{e_i}$ is the one-hot vector of the observed type. The channel has a constant gain and the background a gain that the backbone rescales at each arrival. The whole update of an arrival is

$$
\psi(t_i^{+}) = f_i\, \psi(t_i^{-}) + G(t_i)\,\big(\mathbf{1}_{e_i} - p_i\big). \tag{7a}
$$

The first term is what the theory of the monitored system prescribes for the click. The second is feedback: a kick that the click triggers, which the theory allows and does not prescribe. $p_i$, $\bar a$, $\bar c$ and $b(t_i)$ are all read at $t_i^{-}$, before the click. The worked example below shows the jumps alone.

**Worked example with the smallest numbers.** Take three types (buy, sell, limit), one channel mode and one background mode, so $G$ has 2 rows (one per mode) and 3 columns (one per type). Let

$$
a = (1,\, -1,\, 0), \qquad c = (2,\, 0,\, 1), \qquad b(t_i) = 0.5, \qquad p_i = (0.5,\, 0.3,\, 0.2).
$$

The first row of $G$ is the channel table. The second row is the background table times the size the backbone gives at this arrival:

$$
G(t_i) = \begin{pmatrix} 1 & -1 & 0 \\ 0.5 \cdot 2 & 0.5 \cdot 0 & 0.5 \cdot 1 \end{pmatrix} = \begin{pmatrix} 1 & -1 & 0 \\ 1 & 0 & 0.5 \end{pmatrix}.
$$

If a buy arrives, the surprise is $\mathbf{1}_{\text{buy}} - p_i = (1,0,0) - (0.5, 0.3, 0.2) = (0.5,\, -0.3,\, -0.2)$ and

$$
\Delta\psi = G\,(0.5,\, -0.3,\, -0.2)^{\top} = \begin{pmatrix} 0.5 + 0.3 + 0 \\ 0.5 + 0 - 0.1 \end{pmatrix} = \begin{pmatrix} 0.8 \\ 0.4 \end{pmatrix}.
$$

This is (6) and (7) written out: $\bar a = 0.5 \cdot 1 + 0.3 \cdot (-1) + 0.2 \cdot 0 = 0.2$, so $\Delta Z = 1 - 0.2 = 0.8$; and $\bar c = 0.5 \cdot 2 + 0.3 \cdot 0 + 0.2 \cdot 1 = 1.2$, so $\Delta B = (2 - 1.2) \cdot 0.5 = 0.4$.

| type that arrives | probability | surprise $\mathbf{1}_e - p_i$ | $\Delta Z$ | $\Delta B$ |
|---|---|---|---|---|
| buy | 0.5 | $(0.5,\, -0.3,\, -0.2)$ | $0.8$ | $0.4$ |
| sell | 0.3 | $(-0.5,\, 0.7,\, -0.2)$ | $-1.2$ | $-0.6$ |
| limit | 0.2 | $(-0.5,\, -0.3,\, 0.8)$ | $-0.2$ | $-0.1$ |

Weighted by the probabilities the jumps cancel, which is (9): $0.5 \cdot 0.8 + 0.3 \cdot (-1.2) + 0.2 \cdot (-0.2) = 0$ and $0.5 \cdot 0.4 + 0.3 \cdot (-0.6) + 0.2 \cdot (-0.1) = 0$. A sell moves the state most here, because its table entries ($-1$ and $0$) lie furthest from the expected values ($0.2$ and $1.2$). If the backbone sets $b(t_i) = 1$ at another arrival, the second row doubles to $(2,\, 0,\, 1)$ and so does every $\Delta B$, while the first row and every $\Delta Z$ stay as they are.

**Table against network.** The background is the channel with a neural network setting its gain, so the model contains both forms side by side. The channel keeps a constant table for two reasons. First, $Z_r(t) = \sum_{t_i < t} \big(a_{e_i,r} - \bar a_r(t_i)\big)\, e^{-(t - t_i)/\tau_r}$ is then a plain exponentially weighted sum of the surprises in the flow, which can be read directly (with $a$ at its starting value it is the signed order-flow imbalance at memory $\tau_r$). Second, a group with a constant gain beside a group with a network gain shows in the fit how much the network adds. Nothing technical forces the choice: a network-set gain in the channel would keep (9) and the closed-form compensator (11), as the background shows.

**What the uncentred model does instead of (7).** $B(t_i^{+}) = B(t_i^{-}) + \beta \odot V g(t_i^{+})$, a kick that is the same whatever type the model expected.

## 6. Why centring matters

By construction the jump has mean zero under the model's own type distribution:

$$
\mathbb{E}\big[\Delta\psi(t_i) \,\big|\, \mathcal{H}_{t_i},\ \text{arrival at } t_i\big] = \sum_e p_i(e)\, G(t_i)\big(\mathbf{1}_e - p_i\big) = 0 . \tag{9}
$$

The energy an arrival adds therefore has no interference term on average:

$$
\mathbb{E}\big[\|\psi(t_i^{+})\|^2 \,\big|\, \mathcal{H}_{t_i}\big] = \|\psi(t_i^{-})\|^2 + \mathbb{E}\big[\|\Delta\psi(t_i)\|^2 \,\big|\, \mathcal{H}_{t_i}\big] . \tag{10}
$$

| | amplitude after $k$ arrivals inside one memory | energy | excitation |
|---|---|---|---|
| uncentred kick with common part $m$ | $\approx k\,m$ | $\approx k^2 m^2$ | grows with the recent count |
| centred jump (9) | $\approx \sqrt{k}$ times the rms jump | $\approx k$ times the mean squared jump | the same for every arrival |

Order-book reading: a mode stores only the part of the flow that the model did not expect. If buy-side types keep arriving while the model expects a balanced mix, the jumps share a sign and the mode builds up. If the flow matches the model's expectation, the mode stays near zero.

Three limits apply.

- With the click (6a) the field the jump is added to is $f_i\,\psi(t_i^{-})$, and $f_i$ depends on the type drawn just as the jump does. (9) still holds, and so does $\mathbb{E}\big[\psi(t_i^{-}) \cdot \Delta\psi(t_i)\big] = 0$. The energy relation (10) becomes $\mathbb{E}\|\psi(t_i^{+})\|^2 = \mathbb{E}\big[f_i^2\big]\,\|\psi(t_i^{-})\|^2 + 2\,\psi(t_i^{-}) \cdot \mathbb{E}\big[f_i\, \Delta\psi(t_i)\big] + \mathbb{E}\|\Delta\psi(t_i)\|^2$, in which the middle term need not vanish. The click itself changes the energy by the factor $f_i^2$, which is below 1 whenever the field adds to the reference at the detector that clicked and for every weak reference.
- (9) holds for types drawn from $p_i$, which is the case in simulation. On real data the types follow the market, so wherever $p_i$ is wrong the jumps keep a common component.
- The centring is over the type of an arrival only. The timing part of the innovation, a drift $-\lambda(t)\,\bar a(t)$ between arrivals, is not included, because it would break (1) and with it (11).

## 7. Compensator, likelihood, sampling

From (1), $\frac{d}{du}\log\big(1 + \|\psi\|^2\big) = -\sum_j \gamma_j \psi_j^2 / (1 + \|\psi\|^2)$, so the integral of (4) over a gap is exact:

$$
\Lambda_i = \int_{t_i}^{t_{i+1}} \lambda(t)\, dt = \kappa\, s \left[ \log \frac{1 + \|\psi(t_i^{+})\|^2}{1 + \|\psi(t_{i+1}^{-})\|^2} + d\,(t_{i+1} - t_i) \right]. \tag{11}
$$

The log-likelihood of a stream is

$$
\log L = \sum_i \log \lambda_{e_i}(t_i^{-}) - \sum_i \Lambda_i . \tag{12}
$$

No numerical integration is needed. Two further properties follow from (1) and (4):

$$
\kappa\, s\, d \;\le\; \lambda(t) \;<\; \kappa\, s\,(\gamma_{\max} + d), \qquad \lambda \text{ never rises inside a gap.} \tag{13}
$$

The second property makes the rate at the current elapsed time a valid bound for the rest of the gap, so rollouts are drawn by Ogata thinning under this local bound. At each accepted time the type is drawn from (5), the click (6a) is applied, and the jumps (6) and (7) are added. The click changes nothing between arrivals, so (11), (12) and (13) hold as written.

## 8. Branching ratio and mean rate

Define the number of arrivals still stored in the field, $N(t) = \kappa\, s \log\big(1 + \|\psi(t)\|^2\big)$. By (11) it falls between arrivals exactly at the rate $\lambda - \kappa s d$, and arrival $i$ changes it by

$$
\Delta N_i = \kappa\, s \log \frac{1 + \|\psi(t_i^{+})\|^2}{1 + \|\psi(t_i^{-})\|^2} . \tag{14}
$$

$\Delta N_i$ is the number of later arrivals that arrival $i$ triggers. With $\nu = \mathbb{E}[\Delta N_i]$ the branching ratio, a stationary stream has

$$
\bar\lambda = \frac{\kappa\, s\, d}{1 - \nu} . \tag{15}
$$

While the field is small, (10) and (14) give $\nu \approx \kappa\, s\, \mathbb{E}\|\Delta\psi\|^2$, which does not depend on how many arrivals came just before. This is the linear, Hawkes-like regime that centring is meant to restore.

With the click (6a), $\Delta N_i$ is the sum of two parts, and (15) holds with their sum:

$$
\Delta N_i = \underbrace{\kappa\, s \log \frac{1 + f_i^2\,\|\psi(t_i^{-})\|^2}{1 + \|\psi(t_i^{-})\|^2}}_{\text{the click}} \;+\; \underbrace{\kappa\, s \log \frac{1 + \|\psi(t_i^{+})\|^2}{1 + f_i^2\,\|\psi(t_i^{-})\|^2}}_{\text{the jumps}} . \tag{14a}
$$

The first part is negative whenever $\lvert f_i \rvert < 1$: the click removes arrivals that were stored in the field, as the emission of a photon removes energy from an emitter. The model reports the two means separately (`n_branch_click`, `n_branch_jump`).

## 9. Parameters and starting values

| symbol | shape | role | start |
|---|---|---|---|
| $Q$ | $K \times n$, orthonormal columns | analysers (2) | QR factor of a Gaussian matrix whose columns are shifted to sum to zero, so that $Q^{\top}\mathbf{1} = 0$ at the start |
| $s$ | scalar | gain | field at 10% of capacity at the data rate |
| $r$ | $K$ | free vector behind the reference amplitudes, $\beta = u\,(r - Q Q^{\top} r)$ (2a), with a fixed unit $u$ | $r_e = 1$ and $u = \sqrt{d/K}$ with $d = \bar\lambda_{\text{data}}\,(1 - \nu_Z - \nu_B)/s$, so $\beta_e = \sqrt{d/K}$ for every type and the starting dark rate is that of the earlier model |
| $a_{e,r}$ | $K \times R$ | channel table | $a_{e,r} = \mathrm{sign}_e \cdot \alpha$, $\alpha = \sqrt{\nu_Z / (\rho\, s\, R)}$ |
| $c_{e,p}$ | $K \times P$ | background table | standard normal |
| $V$, $\beta$ | $P \times H$, $P$ | kick size (8) | Xavier; $\beta_p = \sqrt{\nu_B / (0.2\, s\, P)}$ |
| backbone, $W_o$, $b_o$ | | $u(t)$ and the gate | as in SS2P2 (2 layers, $H = 64$) |

$\mathrm{sign}_e$ is $+1$ for types that push the price up (MO at the ask, IS at the bid), $-1$ for the opposite types and $0$ for the rest. $\rho$ is the share of signed arrivals in the training days. The starting branching ratios are $\nu_Z = 0.1$ and $\nu_B = 0.3$.

## 10. First results (checked 2026-11-30 09:41 UTC)

All numbers of this section are for models trained with the earlier rate (3′).

Prediction on the test day (14 Oct 2026), negative log-likelihood per arrival, mean over the checkpoints available for both models:

| coin | uncentred | centred | difference | of which time | of which marks |
|---|---|---|---|---|---|
| BTC (2 seeds) | −1.225 | −0.972 | 0.25 | 0.16 | 0.09 |
| ETH (2 seeds) | −1.069 | −0.759 | 0.31 | 0.11 | 0.20 |
| SOL (3 seeds) | −0.947 | −0.656 | 0.29 | 0.21 | 0.08 |

The centred model predicts worse by 0.25 to 0.31 nats per arrival. No centred rollout had finished at that time, so its Fano factors are not yet known. The uncentred BTC seed 1 checkpoint gave Fano factors of 2,396 at 1 s and 6,335 at 50 s within a sequence, against 61 and 333 for the real stream, and its trace showed the mechanism of section 6: background jumps with mean 0.73 of their rms size, and 94% of the field's arrivals released by the 10 ms background mode.

## 11. Choices that are not the user's

- The form of (7). Centring the uncentred kick $V g(t_i^{+})$ exactly would need the backbone output for all 68 types at every arrival. A type table times a kick size read before the arrival is exactly mean-zero and costs nothing extra.
- Centring over the type only (section 6, second limit).
- The stopped gradient in $\bar a$ and $\bar c$, and no kick for an arrival without a scored type.
- For the click (6a) (the rule is the user's, 2026-12-03: the state after a click of the textbook homodyne counting equations, $\psi \leftarrow \psi / (1 + r_e)$):
  - Keeping the centred jumps and adding them after the click. Without them the field would never leave zero and the arrivals would be a Poisson process at the rate of the reference.
  - No gradient through $f_i$. It is computed in the sequential pass together with $p_i$ and is a fixed number in the parallel pass, which keeps the field linear in the jumps. The gradient of the likelihood therefore does not see how $\beta$ and $Q$ change the click.
  - The floor $\lvert 1 + r_i \rvert \ge 10^{-6}$, and $f_i = 1$ for arrivals without a scored type.
  - The gain $s$ is kept. (6a) is exact for one emitter. With $s$ emitters observed together a click belongs to one of them, and the code gives the state that emitter has after the click to all of them. The stored arrivals $N = \kappa s \log(1 + \|\psi\|^2)$ therefore change by $s$ times what the click of one emitter changes ($s$ is about 500 in the trained checkpoints).
  - The switch: `--mimic2-reference` turns the click on, `--mimic2-no-backaction` turns it off, and a stored configuration without the key `mimic2_backaction` keeps the earlier update.
- For the reference amplitude (the rule (3) with (2a) is the user's, 2026-12-03): building $\beta$ as the part of a free vector orthogonal to the columns of $Q$; the starting values (equal $\beta_e$, columns of the starting frame summing to zero); the numerical floor of $10^{-12}$; factorising $Q$ in double precision in this mode, so that (2a) holds to rounding in double precision when the parameters are stored in single precision; no separate learned dark rate, as (3) has none.
