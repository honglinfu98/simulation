# mimic3 and mimic4: the two models, how events enter their fit, and how they differ

###### tags: `mimic3` `mimic4` `point process` `order book`

Status on 2026-12-08. This note specifies mimic3 and mimic4 as they are implemented, states how the order-book events reach the likelihood that fits them, and compares the two models. mimic3 is the mimic2 decoder (`volume_set_mtpp/models/mimic2_decoder.py`) with centred jumps, the reference amplitude and the click, run as `train.py --decoder-type mimic3` (commit `dc126a3`). mimic4 is a decoder of its own (`volume_set_mtpp/models/mimic4_decoder.py`, `train.py --decoder-type mimic4`), in the working tree and not yet committed. The derivations and checks of mimic3 are in `mimic2_centred_model.md`; here its equations are restated under the rule names of the code (M1 to M9). mimic4 is given in full (rules N1 to N7), because no other note describes it. Both models were trained in one setting, the cluster runs `experiments/mimic3_7d` and `experiments/mimic4_7d`, and every number quoted for a run belongs to that setting.

[TOC]

## 1. The two models in brief

Both models describe one stream of arrivals with one conditional rate per event type. Both are fitted by maximum likelihood through the same loss code, and both use the same neural backbone for a single purpose, the size of part of the feedback. They differ in the state that an arrival writes to and that the rates are read from.

- **mimic3** keeps one field of 18 decaying modes, shared by all 68 types. Each type reads all 18 modes through its own analyser, and a learned gain $s$ scales every rate.
- **mimic4** keeps 68 two-level emitters, one per type. The rate of a type is read from its own emitter alone, and there is no gain.

Section 2 describes the data, sections 3 to 5 the models, section 6 the path of an event into the fit, and section 7 the comparison.

## 2. The data and what a model sees of it

### 2.1 Records, arrivals and types

The book-rule construction writes one file per UTC day. Each line of a day file is one record: an exchange timestamp (an integer number of nanoseconds, feed resolution 1 µs) and the list of book events at that timestamp. An event has a type (limit order LO, cancellation CO, market order MO, inside-spread order IS), a side (bid `b`, ask `a`), a price level and a volume. The loader (`build_day_cache` in `volume_set_mtpp/training/data_loader.py`) skips records without events.

An **arrival** is one record. The vocabulary has $K = 68$ types in a fixed order:

| indices | types |
|---|---|
| 0 to 9, 10 to 19 | `LO_b_L1` to `LO_b_L10`, `LO_a_L1` to `LO_a_L10` |
| 20 to 29, 30 to 39 | `CO_b_L1` to `CO_b_L10`, `CO_a_L1` to `CO_a_L10` |
| 40, 41 | `MO_b_L1`, `MO_a_L1` |
| 42 to 51, 52 to 61 | `IS_b_L1` to `IS_b_L10`, `IS_a_L1` to `IS_a_L10` |
| 62 to 67 | `LO_b_OUT`, `LO_a_OUT`, `CO_b_OUT`, `CO_a_OUT`, `IS_b_OUT`, `IS_a_OUT` (beyond level 10) |

Arrival $i$ is stored as two things.

- The **gap** $\Delta_i = t_i - t_{i-1}$ in seconds. The first record of a day has $\Delta = 0$. Before the likelihood reads a gap it is rounded to the tick of the feed, 1 µs (`snap_gaps`).
- The **mark vector** $m_i \in \{0,1\}^{68}$, with a 1 for every type present in the record. A record can hold several types. On the SOL training days 5 to 6% of the arrivals do (checked 2026-12-05).

The **scored type** $e_i$ is the first active type in vocabulary order (`marks.argmax`). A record that holds a top-10 limit order or cancellation together with a market order is therefore scored as the limit order or cancellation, because indices 0 to 39 come before 40 and 41. A record none of whose events has a vocabulary type is still an arrival with an empty mark vector. The SOL training days contain no such record (same check); BTC and ETH were not checked.

### 2.2 What is kept of a record

| in the record | in the model input | used by |
|---|---|---|
| timestamp | gap $\Delta_i$, rounded to 1 µs | decay of the state, compensator, decay of the backbone |
| set of event types | mark vector $m_i$ | backbone (embedding of all active types) |
| | scored type $e_i$ | the click, the row of the feedback tables, the type term of the loss |
| volumes | stored as $\log(1+v)$ | not used (`use_volume: false`, `volume_head: false`) |
| book state | six features and a regime label, stored | not used (`lob_state_input: false`) |
| order of events inside the record | not stored | |

Neither model sees a price, a volume or the state of the book. The level of an order enters through its type only.

### 2.3 Days, windows and lanes

The runs use the 7 days from 2026-10-08 of Coinbase BTC, ETH and SOL, split by whole days: 8 to 12 Oct for training, 13 Oct for validation, 14 Oct for testing. No window crosses a day boundary.

A **window** is 1,024 consecutive arrivals (the inputs) and the arrival after them (the target), 1,025 scored arrivals in all. Windows do not overlap: the next window starts at the previous target, so that arrival is the target of one window and the first input of the next and is scored in both. On BTC the training days have 51.41 arrivals per second, so a window lasts about 20 s.

For training, the windows of the five days in stream order are cut into 64 contiguous **lanes** of equal length (`StatefulBFNXLoader`). Step $t$ of an epoch takes the $t$-th window of every lane, so one optimiser step reads $64 \times 1{,}025$ arrivals from 64 stretches of the training days. Each lane carries its state from one window to the next (section 6.3). The five BTC days hold about 22 million arrivals (five days at 51.41 per second), which gives about 340 steps per epoch.

## 3. What the two models share

### 3.1 Notation

| symbol | meaning |
|---|---|
| $t_i$, $\Delta_i$, $m_i$, $e_i$ | time, gap, mark vector and scored type of arrival $i$ |
| $t_i^-$, $t_i^+$ | just before and just after arrival $i$ |
| $\lambda_e(t)$, $\lambda(t) = \sum_e \lambda_e(t)$ | rate of type $e$, rate of arrivals of any type |
| $p_i(e) = \lambda_e(t_i^-)/\lambda(t_i^-)$ | the model's type distribution just before arrival $i$ |
| $\mathbf{1}_e$ | one-hot vector of type $e$ |
| $\tau$, $\omega = 1/\tau$, $\gamma = 2\omega$ | memory, amplitude decay rate, energy decay rate of a mode or emitter |
| $\beta_e$ | reference amplitude of the detector of type $e$ |
| $u(t) \in \mathbb{R}^{H}$, $H = 64$ | output of the backbone |
| $g(t) = \sigma(W_o u(t) + b_o) \odot \tanh u(t)$ | gated backbone output |
| $A$, $C$ | the two feedback tables, one row per type that arrives |
| $\kappa$ | calibration factor, 1 in training (section 6.5) |

### 3.2 The backbone

The backbone is that of SS2P2, unchanged: two linear state-space layers with 64 states each. Its input at arrival $i$ is the mean embedding of the types in the record,

$$
\alpha_i = \frac{1}{\lvert m_i \rvert} \sum_{e:\, m_{i,e} = 1} E_e, \qquad E \in \mathbb{R}^{68 \times 64}.
$$

For layer $l = 1, 2$ with state $x^{(l)}$ and $u^{(0)}_i = 0$,

$$
x^{(l)}(t_i^-) = \bar a^{(l)}_i \odot x^{(l)}(t_{i-1}^+) + \big(1 - \bar a^{(l)}_i\big) \odot W^{(l)}_{\mathrm{in}}\, u^{(l-1)}_i, \qquad \bar a^{(l)}_i = \exp\!\big(-\delta^{(l)}_i \Delta_i\big),
$$

$$
u^{(l)}_i = \mathrm{LayerNorm}\Big(W^{(l)}_{\mathrm{skip}}\, u^{(l-1)}_i + \mathrm{GELU}\big(W^{(l)}_{\mathrm{out}}\, x^{(l)}(t_i^-) + b^{(l)}\big)\Big), \qquad x^{(l)}(t_i^+) = x^{(l)}(t_i^-) + W^{(l)}_{\mathrm{imp}}\, \alpha_i .
$$

The decay rates $\delta^{(l)}_i$ are learned (time scales start log-spaced between 0.02 s and 60 s) and are rescaled by a learned function of $u^{(l-1)}_i$. The output is $u(t_i^-) = u^{(2)}_i$. It is computed from states at the left limit, so it has not seen arrival $i$.

In both models the backbone has one role: $g(t_i^-)$ sets the kick sizes $b(t_i)$ of the feedback. The rates and the compensator are read from the field (mimic3) or the emitters (mimic4) and never from $u$ directly. The rate head and the mark head of SS2P2 are deleted.

### 3.3 Feedback: gain times surprise

At arrival $i$ both models add a feedback term of the same form,

$$
G(t_i)\,\big(\mathbf{1}_{e_i} - p_i\big), \tag{F}
$$

built from a constant table $A$ and a table $C$ whose effect is multiplied by the kick sizes $b(t_i)$ from the backbone. Under the model's own type distribution (F) has mean zero, $\sum_e p_i(e)\, G(t_i)(\mathbf{1}_e - p_i) = 0$, so the state stores only the part of the flow that the model did not expect. The shapes of $G$ differ (sections 4.4 and 5.4). An arrival without a scored type adds no feedback in either model.

### 3.4 The likelihood

For a window with $N = 1{,}024$ inputs and one target, started from a carried state, the loss is the negative log-likelihood of a marked point process,

$$
\mathcal{L} = -\sum_{i=1}^{N+1} \Big[ \chi_i \log \lambda_{e_i}(t_i^-) + (1 - \chi_i) \log \lambda(t_i^-) \Big] + \sum_{i=1}^{N+1} \Lambda_i, \qquad \Lambda_i = \int_{t_{i-1}}^{t_i} \lambda(t)\, dt, \tag{L}
$$

with $\chi_i = 1$ when arrival $i$ has a scored type. The code computes (L) as a timing part $-\sum_i \log \lambda(t_i^-) + \sum_i \Lambda_i$ and a type part $-\sum_i \chi_i \log p_i(e_i)$ with weights 1 and 1 (`compute_loss` in `volume_set_mtpp/models/volume_set_mtpp.py`); the two parts add up to (L) because $\lambda\, p_i(e) = \lambda_e$. There is no separate mark head in either model. $\Lambda_i$ has a closed form in both (M7, N4), so no numerical integral is taken.

The loss of a step is the mean of (L) over the 64 lanes. It is a sum over the 1,025 arrivals of a window and is not divided by their number: a loss of 366 per window is 0.357 nats per arrival.

## 4. mimic3: one shared field read by 68 analysers

### 4.1 State

The state is a real vector of $n = R + P = 18$ modes,

$$
\psi(t) = \big(Z_1, \dots, Z_9,\; B_1, \dots, B_9\big) \in \mathbb{R}^{18},
$$

9 channel modes $Z$ and 9 background modes $B$. Both groups use the same nine fixed memories, $\tau \in \{10^{-6}, 10^{-5}, \dots, 10, 100\}$ s. The memories are not trained.

### 4.2 Rates

Type $e$ reads the field through its analyser and a reference amplitude:

$$
\ell_e = Q_{e\cdot} \odot \sqrt{\gamma}, \qquad Q \in \mathbb{R}^{68 \times 18},\; Q^\top Q = I, \qquad \sum_e \beta_e\, \ell_e = 0, \tag{M1}
$$

$$
\boxed{\;\lambda_e(t) = \kappa\, s \left[ \frac{(\ell_e \cdot \psi)^2 + 2 \beta_e\, \ell_e \cdot \psi}{1 + \lVert\psi\rVert^2} + \beta_e^2 \right]\;} \tag{M3h}
$$

$$
\lambda(t) = \kappa\, s \left[ \frac{\sum_j \gamma_j \psi_j^2}{1 + \lVert\psi\rVert^2} + \lVert\beta\rVert^2 \right], \qquad p(e \mid t) = \frac{\lambda_e(t)}{\lambda(t)} . \tag{M4, M5}
$$

$s > 0$ is the learned gain. The condition on $\beta$ in (M1) makes the terms linear in the field cancel in the total, so the total rate (M4) depends on the energy of the field and the type distribution carries its sign.

### 4.3 Between arrivals

$$
\psi_j(t_i + u) = \psi_j(t_i^+)\, e^{-\omega_j u}. \tag{M2}
$$

### 4.4 At an arrival

Two things happen in this order. First the click of detector $e_i$ rescales the whole field by one factor:

$$
\psi(t_i^{c}) = \frac{\psi(t_i^-)}{1 + r_i}, \qquad r_i = \frac{\ell_{e_i} \cdot \psi(t_i^-)}{\beta_{e_i}} . \tag{M6h}
$$

Then the feedback (F) is added, with $G \in \mathbb{R}^{18 \times 68}$:

$$
Z(t_i^+) = Z(t_i^{c}) + A^\top\big(\mathbf{1}_{e_i} - p_i\big), \qquad B(t_i^+) = B(t_i^{c}) + b(t_i) \odot C^\top\big(\mathbf{1}_{e_i} - p_i\big), \tag{M6, M6c}
$$

$$
A,\, C \in \mathbb{R}^{68 \times 9}, \qquad b(t_i) = \eta \odot \big(V g(t_i^-) + v_0\big) \in \mathbb{R}^{9}.
$$

$\eta$ is a fixed unit and $V \in \mathbb{R}^{9 \times 64}$, $v_0$ are learned. The click factor multiplies all 18 modes, so one arrival changes the rates of all 68 types through the click as well as through the jumps.

### 4.5 Compensator and bounds

$$
\Lambda_i = \kappa\, s \left[ \log \frac{1 + \lVert\psi(t_{i-1}^+)\rVert^2}{1 + \lVert\psi(t_i^-)\rVert^2} + \lVert\beta\rVert^2\, \Delta_i \right], \tag{M7}
$$

$$
\kappa\, s\, \lVert\beta\rVert^2 \;\le\; \lambda(t) \;<\; \kappa\, s\, \big(\gamma_{\max} + \lVert\beta\rVert^2\big), \qquad \lambda \text{ never rises inside a gap.} \tag{M9}
$$

With $\gamma_{\max} = 2 \times 10^{6}$ per second the ceiling does not bind in practice ($2.5 \times 10^{9}$ per second at the start on BTC). The number of arrivals stored in the field is $\kappa\, s \log(1 + \lVert\psi\rVert^2)$, and the stationary rate is $\kappa\, s\, \lVert\beta\rVert^2 / (1 - \nu)$ with $\nu$ the mean change of that number at an arrival.

### 4.6 Parameters

| symbol | shape | role | start (BTC values in brackets) |
|---|---|---|---|
| $Q$ | $68 \times 18$ | analysers | orthonormal factor of a Gaussian matrix with centred columns |
| $s$ | scalar | gain | field at 10% of capacity at the data rate (1,269) |
| $\beta$ | 68 | reference amplitudes, the part of a free vector orthogonal to the columns of $Q$ | equal for all types, $s\lVert\beta\rVert^2 = 0.6$ of the data rate (30.84 per second) |
| $A$ | $68 \times 9$ | channel table | $\mathrm{sign}_e \cdot \alpha$ with $\alpha = \sqrt{0.1/(\rho\, s\, 9)}$ (0.0104); $\mathrm{sign}_e$ is $+1$ for MO at the ask and IS at the bid, $-1$ for the opposite types, 0 for the rest |
| $C$ | $68 \times 9$ | background table | standard normal |
| $V$, $v_0$ | $9 \times 64$, 9 | kick sizes | Xavier, zero; unit $\eta = \sqrt{0.3/(0.2 \cdot s \cdot 9)}$ (0.0115) |
| backbone, gate, $E$ | | $u(t)$, $g(t)$ | as in SS2P2 |

$\rho$ is the share of training arrivals whose scored type is signed (0.0814 on BTC). The model has 56,675 trainable parameters: 3,102 in the rows above the backbone, 50,240 in the backbone with gate and embedding, and 3,333 in generic heads of the wrapper that this decoder does not use.

## 5. mimic4: one emitter and one detector per type

### 5.1 State, and where the rules come from

Every type $e$ has its own emitter, a two-level system with a real ground amplitude $c_e$ and a real excited amplitude $x_e$. Only the ray matters, so the code stores the angle $\theta_e$ with $(c_e, x_e) = (\cos\theta_e, \sin\theta_e)$; $\theta_e = 0$ is the empty emitter. Emitter $e$ has a learned memory $\tau_e$ between 1 µs and 100 s, a learned reference amplitude $\beta_e > 0$, and the derived constant $q_e = 2\beta_e/\sqrt{\gamma_e}$.

The emission operator of emitter $e$ is $L_e = \sqrt{\gamma_e}\,|0\rangle\langle 1|$, and its detector sees the emission superposed on the reference, so the detector operator is $L_e + \beta_e$. Homodyne counting with a finite reference (Wiseman and Milburn 1993) gives three rules for the state $\Psi_e = (c_e, x_e)$, and the code uses them unchanged:

- click rate $\lVert (L_e + \beta_e)\Psi_e \rVert^2 / \lVert \Psi_e \rVert^2$, which is N1;
- state after a click $(L_e + \beta_e)\Psi_e$, which is N5;
- evolution without a click $\dot\Psi_e = \big(-\beta_e L_e - \tfrac12 L_e^\top L_e - \tfrac12 \beta_e^2\big)\Psi_e$, that is $\dot c_e = -\beta_e \sqrt{\gamma_e}\, x_e$ and $\dot x_e = -\omega_e x_e$ times a common factor $e^{-\beta_e^2 u/2}$. This is N3, and minus the log of the squared norm it leaves is N4.

The audit of 2026-12-05 checked N1, N3, N4 and N5 against these operators with matrix exponentials, to $10^{-9}$ or better.

### 5.2 Rates

$$
\boxed{\;\lambda_e(t) = \kappa\, \frac{\big(\sqrt{\gamma_e}\, x_e + \beta_e c_e\big)^2 + \beta_e^2 x_e^2}{c_e^2 + x_e^2}\;} \tag{N1}
$$

$$
\lambda(t) = \sum_e \lambda_e(t), \qquad p(e \mid t) = \frac{\lambda_e(t)}{\lambda(t)} . \tag{N2}
$$

The rate of type $e$ depends on emitter $e$ only. An empty emitter emits at $\kappa \beta_e^2$. Over all states of the emitter the rate stays inside a band,

$$
\kappa \left[ \beta_e^2 + \frac{\gamma_e}{2} - \sqrt{\frac{\gamma_e^2}{4} + \beta_e^2 \gamma_e} \right] \;\le\; \lambda_e \;\le\; \kappa \left[ \beta_e^2 + \frac{\gamma_e}{2} + \sqrt{\frac{\gamma_e^2}{4} + \beta_e^2 \gamma_e} \right], \tag{N1b}
$$

so the total rate has a ceiling, the sum of the upper ends. The lower end lies below $\kappa\beta_e^2$: an emitter whose excitation works against its reference emits less than an empty one.

### 5.3 Between arrivals

$$
x_e(u) = x_e\, e^{-\kappa \omega_e u}, \qquad c_e(u) = c_e - q_e \big(1 - e^{-\kappa \omega_e u}\big)\, x_e . \tag{N3}
$$

The second equation has no counterpart in mimic3. With one detector per emitter the balance condition of (M1) would read $\beta_e \sqrt{\gamma_e} = 0$, which holds only without a reference. The reference therefore moves the ground amplitude between arrivals, and the total rate can rise inside a gap.

### 5.4 At an arrival

An arrival of type $e_i$ is a click of emitter $e_i$ and of no other:

$$
\big(c_{e_i}, x_{e_i}\big) \leftarrow \big(\sqrt{\gamma_{e_i}}\, x_{e_i} + \beta_{e_i} c_{e_i},\;\; \beta_{e_i} x_{e_i}\big), \qquad \text{the other 67 emitters stay.} \tag{N5}
$$

In terms of the ratio $\xi_e = x_e / c_e$ this is $\xi_{e_i} \leftarrow \xi_{e_i} / \big(1 + \sqrt{\gamma_{e_i}}\, \xi_{e_i} / \beta_{e_i}\big)$, the rule (M6h) for one emitter with one mode.

Then the feedback (F) kicks every emitter, with $G \in \mathbb{R}^{68 \times 68}$:

$$
x_j \leftarrow x_j + k_j\, c_j \quad \text{for every emitter } j, \qquad k = \Big[A^\top + \mathrm{diag}\big(b(t_i)\big)\, C^\top\Big]\big(\mathbf{1}_{e_i} - p_i\big), \tag{N6}
$$

$$
A,\, C \in \mathbb{R}^{68 \times 68}, \qquad b(t_i) = \eta \odot \big(V g(t_i^-) + v_0\big) \in \mathbb{R}^{68}.
$$

Row $e'$ of a table is what an arrival of type $e'$ does, and column $j$ is the emitter it does it to. A kick adds $k_j$ to the ratio $\xi_j$. The click is what the theory prescribes; the kicks are feedback, which the theory allows and does not prescribe. They are the only link between types.

### 5.5 Compensator, bound for sampling, stored arrivals

$$
\Lambda_i = \sum_e \left[ \kappa\, \beta_e^2\, \Delta_i - \log \frac{c_e(\Delta_i)^2 + x_e(\Delta_i)^2}{c_e^2 + x_e^2} \right], \tag{N4}
$$

with $(c_e, x_e)$ the state at $t_{i-1}^+$ and $(c_e(\Delta_i), x_e(\Delta_i))$ from N3.

Because the total rate can rise inside a gap, the rate at the current time is no bound for the rest of the gap. The sampler uses the sum over emitters of the supremum of each emitter's rate over the rest of its path (`local_rate_bound`), which follows from N1b and the fact that the angle of an emitter moves in one direction under N3.

The number of arrivals stored in the emitters is

$$
N(t) = \sum_e \log \frac{c_e^2 + x_e^2}{\big(c_e - q_e x_e\big)^2} . \tag{N7}
$$

It falls between arrivals at the rate $\lambda - \kappa \sum_e \beta_e^2$, so the stationary rate is $\kappa \sum_e \beta_e^2 / (1 - \nu)$ with $\nu$ the mean change of $N$ at an arrival.

### 5.6 The factor $\kappa$

In mimic4 $\kappa$ is the clock of the emitters. It multiplies the rates and the decay together ($\gamma_e$ and $\beta_e^2$ both times $\kappa$), so the simulated system is again a set of emitters under N1 to N5. A factor on the rates alone would be a gain. A calibrated $\kappa > 1$ therefore shortens every memory by $1/\kappa$ in the rollouts.

### 5.7 Parameters

| symbol | shape | role | start (BTC values in brackets) |
|---|---|---|---|
| $\tau_e$ | 68 | memory, $\log \tau_e = \log \tau^0_e + 4\, m_e$ clamped to $[10^{-6}, 100]$ s | $\tau^0_e$ = mean time between two arrivals of type $e$ on the training days, clipped to the range (0.20 s to 100 s, median 1.95 s); or one value for all with `--mimic4-memory-start` |
| $\beta_e$ | 68 | reference amplitude, $\log \beta_e = \log \beta^0_e + r_e$ | $(\beta^0_e)^2 = (1 - \nu_0)$ times the rate of type $e$, $\nu_0$ the starting branching ratio (0.112; $\sum_e \beta_e^2 = 45.66$ per second) |
| $A$ | $68 \times 68$ | constant kick table | standard normal times a unit per emitter, $\alpha_j = \sqrt{0.1\, \mathrm{share}_j / (1 + q_j^2)}$ |
| $C$ | $68 \times 68$ | kick table scaled by the backbone | standard normal |
| $V$, $v_0$ | $68 \times 64$, 68 | kick sizes | Xavier, zero; unit $\eta_j = \sqrt{0.3\, \mathrm{share}_j / \big((1 + q_j^2) \cdot 0.11\big)}$ |
| backbone, gate, $E$ | | $u(t)$, $g(t)$ | as in SS2P2 |

$\mathrm{share}_j$ is the share of type $j$ among the training arrivals. The model has 67,377 trainable parameters: 13,804 in the rows above the backbone, 50,240 in the backbone with gate and embedding (the same as mimic3), and the same 3,333 unused ones. At the start on BTC the bands (N1b) sum to 11.4 per second at the lower end and 182.7 per second at the upper end.

## 6. How the events enter the fit

An event reaches the fitted parameters on four routes. As part of the history it changes the state from which later arrivals are scored (6.1). As an outcome it is scored itself (6.2). Both together determine which parameters receive a gradient from it (6.3). Counts over the training days set the starting values (6.4). The validation day selects the checkpoint and fixes $\kappa$ (6.5).

### 6.1 An arrival as history: one step of the forward pass

Take a record at 12:00:00.000250 with two events, a cancellation at ask level 2 and a limit order at ask level 1, 180 µs after the previous record. Its gap is $\Delta_i = 1.8 \times 10^{-4}$ s. Its mark vector has ones at index 10 (`LO_a_L1`) and index 31 (`CO_a_L2`), and its scored type is $e_i = 10$.

| step | mimic3 | mimic4 |
|---|---|---|
| 1. decay over $\Delta_i$ | every mode by $e^{-\omega_j \Delta_i}$ (M2): the 100 µs modes keep 0.165 of their amplitude, the 1 ms modes 0.835, the 1 s modes 0.9998 | every emitter by N3: an emitter with a memory of 1 s keeps 0.9998 of $x_e$, and its $c_e$ falls by $q_e \cdot 0.00018 \cdot x_e$ |
| 2. read at $t_i^-$ | 68 rates from the field (M3h), hence $p_i$; kick sizes $b(t_i) \in \mathbb{R}^9$ from the backbone | 68 rates, one per emitter (N1), hence $p_i$; kick sizes $b(t_i) \in \mathbb{R}^{68}$ from the backbone |
| 3. click of detector 10 | all 18 modes times $1/(1 + r_i)$ (M6h) | emitter 10 alone (N5) |
| 4. feedback | $A^\top(\mathbf{1}_{10} - p_i)$ to the 9 channel modes, $b \odot C^\top(\mathbf{1}_{10} - p_i)$ to the 9 background modes | $k = [A^\top + \mathrm{diag}(b)\, C^\top](\mathbf{1}_{10} - p_i)$ to all 68 emitters (N6) |
| 5. backbone | both layers receive $W_{\mathrm{imp}}\, \alpha_i$ with $\alpha_i = (E_{10} + E_{31})/2$ | the same |

Three parts of the record are used. The gap sets the decay in step 1. The scored type picks the detector in step 3 and the row of the tables in step 4. The whole mark vector enters the backbone in step 5 and from there the kick sizes of later arrivals. The cancellation at ask level 2 appears in step 5 only: the field and the emitters never see the second type of a record.

Steps 1 to 4 are computed twice. A sequential pass without gradients (CPU, double precision) walks the window arrival by arrival and yields $p_i$ and, in mimic3, the click factors. A parallel pass with gradients then rebuilds the states with those quantities held fixed, by a doubling scan: of a linear recursion in mimic3, of products of $2 \times 2$ matrices per emitter in mimic4.

### 6.2 An arrival as outcome: its terms in the loss

Arrival $i$ adds two terms to (L).

- $-\log \lambda_{e_i}(t_i^-)$, read in step 2 before the click, the feedback and the backbone impulse of the same arrival. The arrival is scored from a state that has not seen it. This term rewards a high rate of the type that arrived at the moment it arrived. An arrival without a scored type contributes $-\log \lambda(t_i^-)$ instead.
- $\Lambda_i$, the expected number of arrivals of any type over the gap before it, from the state at $t_{i-1}^+$ (M7 or N4). This term charges for rate held while nothing arrived.

The target of a window adds the same two terms from the state after the last input. Its click and feedback are applied when it comes back as the first input of the next window.

### 6.3 Which parameters an event trains

A gradient reaches a parameter only along the paths below.

| parameter | mimic3: reaches the loss through | mimic4: reaches the loss through |
|---|---|---|
| gain $s$ | $\log s$ in every $\log\lambda$, and the factor of every $\Lambda_i$ | (no gain) |
| analysers $Q$ | $\ell_{e_i}$ in $\log\lambda_{e_i}$ | (no analysers) |
| reference $\beta$ | $\log\lambda_{e_i}$ and $\lVert\beta\rVert^2 \Delta_i$ in M7 | N1, $q_e$ in N3, N4, and the click N5 |
| memories | fixed | $\tau_e$: decay and $q_e$ in N3, $\gamma_e$ in N1 and N5 |
| tables $A$, $C$ | the feedback of earlier arrivals $j < i$ in the window (row $e_j$ with weight 1, every row $e$ with weight $-p_j(e)$ from the centring), through $\psi$ at later left limits and gap starts | the feedback of earlier arrivals in the window (same weights), through the kicked emitters |
| $V$, $v_0$, backbone, $E$ | kick sizes of the 9 background modes | kick sizes of the 68 emitters |
| held fixed in the gradient | $p_i$ inside (F), and the click factor $1/(1+r_i)$ | $p_i$ inside (F) |

Four limits follow from how the windows are processed.

- **Truncation.** The state at the end of a window is handed to the next window of the lane as a number without a gradient (truncated backpropagation through time). An event therefore trains parameters only through arrivals of its own window, at most 1,024 arrivals or about 20 s later on BTC. Memory longer than a window is fitted through the values of the carried state and not through gradients across the boundary.
- **Cold starts.** At the first step of an epoch and at each day boundary a lane starts cold: field zero (mimic3), emitters empty (mimic4), backbone at its learned initial state. Slow modes are empty for the first seconds of such a stretch, and the arrivals there are scored from that state.
- **The click.** In mimic3 the gradient does not see how $\beta$ and $Q$ change the click. In mimic4 the click is one of the $2 \times 2$ matrices and carries gradients to $\beta_e$ and $\tau_e$.
- **The memory bound of mimic4.** The clamp on $\log\tau_e$ has zero gradient beyond the bound, so an emitter whose memory has passed 100 s stays there.

One optimiser step uses the mean of (L) over the 64 lanes, with the gradient norm clipped at 0.5, AdamW at learning rate $2 \times 10^{-3}$ and weight decay $10^{-6}$, for 12 epochs and three training seeds.

The two models differ in what belongs to one type and what is shared. In mimic3 a type owns its analyser (18 numbers), its reference amplitude and its rows of $A$ and $C$ (18 numbers); the field it reads is shared, so the arrivals of all types shape it. In mimic4 a type owns the whole state its rate is read from: its memory, its reference amplitude, and column $e$ of the two tables (136 numbers), which holds everything other types do to its emitter. In both models the term $-\log\lambda_e$ that rewards the rate of type $e$ occurs only at arrivals of type $e$, while the compensator charges for that rate in every gap. For a rare type the reward is therefore seen seldom. On BTC the two market-order types and the inside-spread types at levels 2 to 10, 20 types together, make up 0.65% of the arrivals.

### 6.4 Counts over the training days that set starting values

| statistic of the five training days | BTC | sets |
|---|---|---|
| arrivals per second | 51.41 | mimic3: gain $s$, reference rate, units $\alpha$, $\eta$. mimic4: the rate given to a type that never occurs ($10^{-5}$ of it) |
| share of arrivals whose scored type is signed (MO, IS) | 0.0814 | mimic3: unit $\alpha$ of the table $A$ |
| arrivals per second of every scored type | 68 values | mimic4: starting memory $\tau^0_e$, starting reference $\beta^0_e$, units $\alpha_j$, $\eta_j$ |

These numbers come from the training split only and are saved in the configuration of the checkpoint. The type signs behind the starting table $A$ of mimic3 come from the vocabulary and not from the data.

### 6.5 The validation day and the test day

- **Checkpoint and learning rate.** After each epoch the validation day is scored in one lane with the state carried from the first arrival of the day (`evaluate_stateful`). The checkpoint with the lowest validation loss is the model that every later stage uses, and the learning rate is halved when the validation loss has not improved for 5 epochs.
- **Calibration of $\kappa$.** With the parameters fixed, $\kappa$ is set by bisection so that simulated streams have the arrival rate of the validation day (bracket step 1.25, Ogata thinning, accepted when a full-scale check is within 15% of the target). In mimic3 $\kappa$ multiplies the rates. In mimic4 it is the clock (section 5.6).
- **Test day.** The events of 14 Oct are used for scoring only.

## 7. Comparison

### 7.1 Side by side

| aspect | mimic3 | mimic4 |
|---|---|---|
| state | one field $\psi \in \mathbb{R}^{18}$, shared by all types | 68 emitters, one ray $(c_e, x_e)$ per type |
| memories | nine fixed, 1 µs to 100 s by decades, each used by one channel and one background mode | one per type, learned inside 1 µs to 100 s |
| how a type reads the state | analyser $\ell_e$ over all 18 modes | its own emitter only |
| reference | $\beta_e$ of either sign with $\sum_e \beta_e \ell_e = 0$ (balanced) | $\beta_e > 0$, no balance condition |
| gain | learned $s$ (1,269 at the start on BTC, 403 to 534 after training) | none |
| type rate | (M3h) | (N1) |
| range of the total rate | $[\kappa s \lVert\beta\rVert^2,\; \kappa s(\gamma_{\max} + \lVert\beta\rVert^2))$, ceiling far above the data | sum of the bands (N1b): 11.4 to 182.7 per second at the start on BTC |
| inside a gap | every mode decays; total rate never rises | $x_e$ decays, the reference moves $c_e$; total rate can rise |
| click | one factor on all 18 modes, so all 68 rates change; exact for one emitter and applied to $s$ of them | emitter $e_i$ alone; exact |
| feedback $G$ | $18 \times 68$: $A$ ($68 \times 9$) constant, $C$ ($68 \times 9$) times 9 backbone sizes | $68 \times 68$: $A$ ($68 \times 68$) constant, $C$ ($68 \times 68$) times 68 backbone sizes |
| link between types | the shared field and the jumps | the kicks only |
| compensator | closed form (M7) | closed form (N4) |
| stored arrivals | $\kappa s \log(1 + \lVert\psi\rVert^2)$ | (N7) |
| $\kappa$ in rollouts | multiplies the rates | scales the clock, rates and decay together |
| bound for thinning | the current total rate | sum over emitters of the supremum over the rest of the path |
| gradient through the click | no | yes |
| trainable parameters | 56,675 (3,102 outside the backbone) | 67,377 (13,804 outside the backbone) |
| starting values from the data | total rate, signed share | rate of every type |

### 7.2 The response of one type to an arrival of another

While the field or the excitation is small, both models are linear in the feedback, and the comparison can be read off as a kernel. To first order, and leaving the click aside, an arrival whose feedback is $G(\mathbf{1}_{e'} - p)$ changes the rate of type $e$ at lag $u$ by

$$
\text{mimic3:}\quad 2\,\kappa\, s\, \beta_e \sum_{j=1}^{18} Q_{ej} \sqrt{\gamma_j}\; e^{-\omega_j u}\, \big[G(\mathbf{1}_{e'} - p)\big]_j ,
$$

$$
\text{mimic4:}\quad 2\,\kappa\, \beta_e \sqrt{\gamma_e}\; e^{-\kappa\omega_e u}\, \big[G(\mathbf{1}_{e'} - p)\big]_e .
$$

Both expressions were checked against the decoders with the BTC starting values. In mimic4 the relative error was $1.4 \times 10^{-6}$ for a kick of $10^{-6}$. In mimic3 its median over the 68 types was $10^{-4}$ for a field of size $10^{-7}$, which is the size of the neglected term $\ell_e \cdot \psi / (2\beta_e)$ ($\sqrt{\gamma}$ reaches 1,414 in the 1 µs modes).

- **Over time.** In mimic3 the response of any type is a mix of nine exponentials from 1 µs to 100 s, and what the fit sets is the mix. In mimic4 it is one exponential with the memory of the receiving type, and what the fit sets is that memory.
- **Across types.** In mimic3 the 68 by 68 pattern of responses passes through 18 modes, so at any lag it has rank at most 18. In mimic4 it is a full 68 by 68 table (two of them, one scaled by the backbone).
- **Fast and lasting.** The emission rate of a mode is tied to its decay rate. mimic3 has fast and slow modes at once. A mimic4 emitter with a long memory has a narrow band (N1b): the 20 BTC emitters that sat at 100 s after the first epoch could each emit at most 0.03 to 0.05 arrivals per second.

### 7.3 Consistency with the physical picture

In mimic3 each equation is the textbook one for a single emitter, and the gain $s$ stands for $s$ emitters observed together. A click belongs to one of them, and the code gives the state after that click to all, so the stored arrivals change by $s$ times what one click changes. mimic4 removes this departure: one emitter per detector label, no gain, every rule exact. The price is the bounded total rate of 7.1 and the single memory per type of 7.2.

### 7.4 What the runs showed

The numbers below were read from `experiments/mimic4_7d/ALL_REPORTS.txt` on 2026-12-07. They were not read again when this note was written. All are for the test day, means over the three training seeds.

| negative log-likelihood per arrival | BTC | ETH | SOL |
|---|---|---|---|
| mimic3 | $-1.042$ | $-0.790$ | $-0.839$ |
| mimic4 | $-0.056$ | $0.333$ | $0.575$ |
| difference | 0.986 | 1.123 | 1.414 |

| type accuracy | BTC | ETH | SOL |
|---|---|---|---|
| mimic3 | 0.165 | 0.104 | 0.202 |
| mimic4 | 0.121 | 0.100 | 0.131 |

| over the three coins | real | mimic3 | mimic4 |
|---|---|---|---|
| KS distance of the rescaled gaps | | 0.06 | 0.45 to 0.58 |
| Fano factor at 1 s, inside 600 s sequences | 33 to 59 | 15 to 38 | 1.3 to 2.1 |
| Fano factor at 50 s, inside 600 s sequences | 165 to 403 | 43 to 676 | 1.4 to 3.0 |
| branching ratio $\nu$ | | 0.75 to 0.85 | 0.13 to 0.40 |

mimic4 predicts worse by about 1 to 1.4 nats per arrival, and its rollouts are close to a Poisson process. Four qualifications apply.

- The upper end 676 of mimic3 at 50 s is ETH seed 1, whose rollouts are not stationary (rate of the first half over the second half 0.62 to 0.67). ETH seed 2 of mimic3 failed its calibration, so the rollout rows of mimic3 on ETH rest on seeds 1 and 3.
- mimic4 had not converged: the validation loss was still falling at epoch 12 in all nine tasks. On BTC the loss per window on the validation day was 343, 259 and 243 after epochs 1 to 3 for seed 2, against 366 for a Poisson process with the day's own rate and type shares, and $-40$, $-325$ and $-560$ for mimic3.
- At the end of training 20 of 68 emitters sat at the 100 s bound in every BTC seed, 11 to 13 on ETH and 19 to 22 on SOL (the dead zone of section 6.3).
- The start of the memories at each type's own inter-arrival time was my choice. In a three-epoch test on SOL seed 1 the validation loss per window after epochs 1, 2 and 3 was 947, 923 and 882 with that start and 323, 324 and 325 with every memory started at 0.01 s (mimic3: 474, $-101$ and $-281$). Part of the gap in the tables therefore belongs to the start and not to the model. No full run with the 0.01 s start exists.

## 8. Choices that are not the user's

The user fixed the names, the click of the textbook equations in mimic3, the arrangement of mimic4 (one emitter and one detector per type) and the common setting of the runs. The following are mine.

- mimic4: one learned memory per emitter inside 1 µs to 100 s, its parameterisation with a clamp, and its start at the type's inter-arrival time.
- mimic4: $\kappa$ as the clock of the emitters.
- mimic4: feedback in the form of mimic3's centred jumps with two tables, and their starting sizes (0.1 and 0.3 stored arrivals per arrival, shared among emitters by the type's share).
- mimic4: the start of the reference, $(\beta^0_e)^2 = (1 - \nu_0)$ times the type's rate.
- Both: no feedback and no click for an arrival without a scored type; $p_i$ held fixed in the gradient of the feedback.
- mimic3: the choices listed in section 11 of `mimic2_centred_model.md`.

## 9. Where each part is in the code

| part | mimic3 | mimic4 |
|---|---|---|
| decoder | `models/mimic2_decoder.py`, `Mimic2Decoder` with `bg_centre`, `reference`, `backaction` | `models/mimic4_decoder.py`, `Mimic4Decoder` |
| type rates | `field_type_rates` | `_rates_cx`, `field_type_rates` |
| between arrivals | `_decay_field` | `_flow` |
| sequential pass (no gradients) | `_mark_probs` | `_sequential` |
| parallel pass (gradients) | `_field_scan`, `_scan_doubling` | `_field_scan`, `_prefix_products` |
| compensator | `closed_gap_compensators` | `closed_gap_compensators` |
| starting values | `mimic2_init_scales` | `mimic4_init_scales` |
| sampler | `simulate_stream_closed` in `evaluation/stylized_facts.py` | `simulate_stream_mimic4` in the same file |
| tests | `tests/test_mimic2.py` (19) | `tests/test_mimic4.py` (14) |

Shared: the loss in `VolumeSetMTPP.compute_loss` (`models/volume_set_mtpp.py`); records, windows and lanes in `training/data_loader.py` (`build_day_cache`, `CompactBFNXEventDataset`, `StatefulBFNXLoader`, `ZoneStreamLoader`); the training and validation loops in `training/train.py` (`train_epoch_tbptt`, `evaluate_stateful`); the backbone in `models/s2p2_decoder.py` and `models/ss2p2_decoder.py`. All paths are under `volume_set_mtpp/`.

Numerical floors: $10^{-12}$ inside the rate of every type (mimic3) or emitter (mimic4), $10^{-8}$ added to the total rate inside its logarithm in the loss, and $\lvert 1 + r_i \rvert \ge 10^{-6}$ in the click of mimic3.
