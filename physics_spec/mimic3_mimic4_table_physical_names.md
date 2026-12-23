# mimic3 and mimic4 in mathematical terms: the six rows of the comparison table, derived

###### tags: `mimic3` `mimic4` `point process` `homodyne counting`

Status on 2026-12-09. This note writes mimic3 and mimic4 as two instances of one detection scheme and derives each row of the comparison table in section 1 from the definitions. The definitions follow the code as it is in the working tree (`volume_set_mtpp/models/mimic2_decoder.py` with the mimic3 switches, `volume_set_mtpp/models/mimic4_decoder.py`). Every derived statement was tested against the two decoders with `physics_spec/mimic3_mimic4_table_checks.py` (section 8). Section 6 gives the prediction metrics and the simulated stylized facts of the two models in their common run. The data, the likelihood and the parameter tables are in `mimic3_mimic4_models.md` and are not repeated here.

[TOC]

## 1. The table and where each row is derived

| aspect | mimic3 | mimic4 | derived in |
|---|---|---|---|
| state | one shared state, 18 modes | 68 states, one per event type | Proposition 1 |
| memories | 9 fixed (1 µs to 100 s), shared by all types | one learned per type, same range | Proposition 2 |
| gain | learned, 403 to 534 on BTC | none, so each type's rate is bounded | Proposition 3 |
| after an arrival | click changes the whole shared state | click changes only the arriving type's state | Proposition 4 |
| link between types | the shared state, plus centred jumps | kicks only (68 × 68 tables) | Proposition 5 |
| $\kappa$ in rollouts | multiplies the rates | scales the clock (rates and decay together) | Proposition 6 |

Section 2 fixes the notation. Section 3 states the scheme and the two models. Section 4 has one proposition per row. Section 5 traces the six rows back to four choices. Section 6 reports how the two fitted models performed.

## 2. Setting and notation

A stream is a sequence of arrivals $(t_i, e_i)$, $i = 1, 2, \dots$, with times $t_1 < t_2 < \dots$ and scored types $e_i \in \{1, \dots, K\}$, $K = 68$. The gap is $\Delta_i = t_i - t_{i-1}$, and $t_i^-$, $t_i^+$ are the instants just before and just after arrival $i$.

A model gives every type a conditional rate $\lambda_e(t)$ given the arrivals before $t$. The total rate is $\lambda = \sum_e \lambda_e$, the type distribution just before arrival $i$ is $p_i(e) = \lambda_e(t_i^-)/\lambda(t_i^-)$, and the compensator of a gap is $\Lambda_i = \int_{t_{i-1}}^{t_i} \lambda(t)\,dt$. The log-likelihood of a stretch of arrivals is $\sum_i \big[\log \lambda_{e_i}(t_i^-) - \Lambda_i\big]$.

Both models are piecewise deterministic. A state follows a deterministic flow between arrivals, the rates are functions of the state, and an arrival of type $e$ maps the state to a new one. A model is therefore specified by its state space, its flow, its rate functions and its arrival map.

| symbol | meaning |
|---|---|
| $\tau$, $\omega = 1/\tau$, $\gamma = 2\omega$ | memory, decay rate of an amplitude, decay rate of its square |
| $\beta_e$ | reference amplitude of detector $e$ |
| $\mathbf{1}_e$ | one-hot vector of type $e$ in $\mathbb{R}^{68}$ |
| $b(t_i)$ | kick sizes at arrival $i$, set by the backbone |
| $\kappa$ | calibration factor: 1 in training, fixed on the validation day for rollouts |

**The backbone.** Both models take kick sizes $b(t_i) = \eta \odot \big(V g(t_i^-) + v_0\big)$ from the output of a neural backbone at the left limit of the arrival, with $b \in \mathbb{R}^{9}$ in mimic3 and $b \in \mathbb{R}^{68}$ in mimic4. $b(t_i)$ is a deterministic function of the arrivals before $t_i$. The propositions hold for any values of $b(t_i)$. The one place where the backbone limits a statement is Proposition 6, and it is said there.

## 3. One detection scheme, two instances

### 3.1 The scheme

**Definition 1 (detection scheme).** Take a real vector space $\mathcal{H}$, linear operators $L_1, \dots, L_K$ on it (emission into detector $e$), reference amplitudes $\beta_1, \dots, \beta_K$, and a number of copies $s$. The detector operator of type $e$ is $D_e = L_e + \beta_e I$. The state is a non-zero vector $\Psi \in \mathcal{H}$, and only its ray matters. Four rules follow.

$$
\rho_e(\Psi) = \frac{\lVert D_e \Psi \rVert^2}{\lVert \Psi \rVert^2}, \qquad \lambda_e = \kappa\, s\, \rho_e(\Psi) \tag{D1}
$$

$$
\text{click of detector } e: \qquad \Psi \leftarrow D_e \Psi \tag{D2}
$$

$$
\text{no click}: \qquad \frac{d\Psi}{du} = -\Big( \sum_e \beta_e L_e + \tfrac12 \sum_e L_e^\top L_e + \tfrac12 \sum_e \beta_e^2 \Big) \Psi \tag{D3}
$$

$$
\Lambda = \kappa\, s \int_0^{\Delta} \sum_e \rho_e\big(\Psi(u)\big)\, du \tag{D4}
$$

These are the rules of photon counting behind a reference field of finite amplitude (homodyne counting, Wiseman and Milburn 1993), written for real amplitudes. (D1) is the click rate of one copy, (D2) the state after a click, (D3) the evolution while no detector clicks, including the Hamiltonian term that comes with the reference. The factor $\kappa$ is written as the multiplier it is in mimic3; mimic4 places it differently (Definition 3).

**Lemma 1 (the compensator is a difference of logs).** Along (D3),

$$
\frac{d}{du} \lVert \Psi \rVert^2 = -\sum_e \lVert D_e \Psi \rVert^2, \qquad \text{so} \qquad \int_0^{\Delta} \sum_e \rho_e\big(\Psi(u)\big)\, du = -\log \frac{\lVert \Psi(\Delta) \rVert^2}{\lVert \Psi(0) \rVert^2}.
$$

*Proof.* $\frac{d}{du}\lVert\Psi\rVert^2 = 2\,\Psi^\top \dot\Psi = -\Psi^\top \big[ \sum_e \beta_e (L_e + L_e^\top) + \sum_e L_e^\top L_e + \sum_e \beta_e^2 \big] \Psi = -\sum_e \Psi^\top (L_e + \beta_e)^\top (L_e + \beta_e) \Psi$, where $\Psi^\top L_e \Psi = \Psi^\top L_e^\top \Psi$ was used. Dividing by $\lVert\Psi\rVert^2$ gives $\frac{d}{du} \log \lVert\Psi\rVert^2 = -\sum_e \rho_e$, and integrating gives the second statement. $\square$

**Lemma 2 (band of one detector).** $\rho_e(\Psi)$ lies between the smallest and the largest eigenvalue of $D_e^\top D_e$ and reaches both. If $L_e = \lvert 0 \rangle\langle v \rvert$ with a unit vector $\lvert 0 \rangle$ and $v \perp \lvert 0 \rangle$, the eigenvalues are $\beta_e^2$ on everything orthogonal to $\lvert 0 \rangle$ and $v$, and

$$
\mu_\pm = \beta_e^2 + \frac{\lVert v \rVert^2}{2} \pm \sqrt{\frac{\lVert v \rVert^4}{4} + \beta_e^2 \lVert v \rVert^2} = \beta_e^2 \Big( \sqrt{1 + q^{-2}} \pm q^{-1} \Big)^2, \qquad q = \frac{2 \lvert \beta_e \rvert}{\lVert v \rVert}, \qquad \mu_+ \mu_- = \beta_e^4 .
$$

*Proof.* $\rho_e$ is the Rayleigh quotient of $D_e^\top D_e = \beta_e^2 I + \beta_e \big( \lvert 0 \rangle\langle v \rvert + \lvert v \rangle\langle 0 \rvert \big) + \lvert v \rangle\langle v \rvert$. This matrix maps the plane spanned by $\lvert 0 \rangle$ and $v$ into itself and equals $\beta_e^2$ on the orthogonal complement. In the orthonormal basis $(\lvert 0 \rangle, v/\lVert v \rVert)$ of the plane it is $\begin{pmatrix} \beta_e^2 & \beta_e \lVert v \rVert \\ \beta_e \lVert v \rVert & \beta_e^2 + \lVert v \rVert^2 \end{pmatrix}$, with trace $2\beta_e^2 + \lVert v \rVert^2$ and determinant $\beta_e^4$. $\square$

**Feedback.** The theory allows any operation on the state that is conditioned on the record. Both models add one after the click: a vector proportional to the surprise $\mathbf{1}_{e_i} - p_i$ is added to the excited part of the state in units of its ground part (rules M6, M6c and N6 below). Under the model's own type distribution this addition has mean zero.

### 3.2 mimic3: one space of 18 modes, 68 detectors, $s$ copies

**Definition 2 (mimic3).**

- *Space.* $\mathcal{H} = \mathbb{R} \oplus \mathbb{R}^{18}$ with $\Psi = (\Psi_0, \tilde\psi)$. The **field** is the representative with first component 1, $\psi = \tilde\psi / \Psi_0 \in \mathbb{R}^{18}$. Its components are nine channel modes and nine background modes, $\psi = (Z_1, \dots, Z_9, B_1, \dots, B_9)$.
- *Memories.* $\tau_j \in \{10^{-6}, 10^{-5}, \dots, 10, 100\}$ s for $j = 1, \dots, 9$, and mode $9 + j$ has the memory of mode $j$. They are constants. $\omega_j = 1/\tau_j$ and $\gamma_j = 2\omega_j$.
- *Analysers.* $Q \in \mathbb{R}^{68 \times 18}$ with $Q^\top Q = I$ is learned, $\ell_e = \big( Q_{e1} \sqrt{\gamma_1}, \dots, Q_{e,18} \sqrt{\gamma_{18}} \big)$, and $L_e = \lvert 0 \rangle\langle \ell_e \rvert$, that is $L_e (\Psi_0, \tilde\psi) = (\ell_e \cdot \tilde\psi,\, 0)$. All 68 operators act on the same 18 modes.
- *Reference.* $\beta \in \mathbb{R}^{68}$ is learned inside the subspace $Q^\top \beta = 0$.
- *Copies.* The gain $s > 0$ is learned.
- *Feedback tables.* $A, C \in \mathbb{R}^{68 \times 9}$ are learned.

The two constraints give two identities,

$$
\sum_e L_e^\top L_e = 0 \oplus \mathrm{diag}(\gamma), \qquad \sum_e \beta_e L_e = \Big\lvert 0 \Big\rangle\Big\langle \sum_e \beta_e \ell_e \Big\rvert = 0, \tag{S}
$$

the first because $\sum_e \ell_e \ell_e^\top = \mathrm{diag}(\sqrt\gamma)\, Q^\top Q\, \mathrm{diag}(\sqrt\gamma)$, the second because $\sum_e \beta_e \ell_e = \sqrt\gamma \odot Q^\top \beta$. The second is the balanced arrangement of the references. With (S) the four rules become the rules of the code:

$$
\lambda_e = \kappa\, s\, \frac{(\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 \lVert\psi\rVert^2}{1 + \lVert\psi\rVert^2} = \kappa\, s \left[ \frac{(\ell_e \cdot \psi)^2 + 2 \beta_e\, \ell_e \cdot \psi}{1 + \lVert\psi\rVert^2} + \beta_e^2 \right] \tag{M3h}
$$

$$
\lambda = \kappa\, s \left[ \frac{\sum_j \gamma_j \psi_j^2}{1 + \lVert\psi\rVert^2} + \lVert\beta\rVert^2 \right] \tag{M4}
$$

$$
\psi_j(u) = \psi_j\, e^{-\omega_j u} \tag{M2}
$$

$$
\text{at arrival } i: \qquad \psi \leftarrow \frac{\psi}{1 + r_i}, \quad r_i = \frac{\ell_{e_i} \cdot \psi(t_i^-)}{\beta_{e_i}}, \qquad \text{then} \qquad \psi \leftarrow \psi + G^{(3)}(t_i) \big( \mathbf{1}_{e_i} - p_i \big) \tag{M6h, M6, M6c}
$$

$$
G^{(3)}(t_i) = \begin{pmatrix} A^\top \\ \mathrm{diag}\big(b(t_i)\big)\, C^\top \end{pmatrix} \in \mathbb{R}^{18 \times 68}
$$

$$
\Lambda_i = \kappa\, s \left[ \log \frac{1 + \lVert\psi(t_{i-1}^+)\rVert^2}{1 + \lVert\psi(t_i^-)\rVert^2} + \lVert\beta\rVert^2 \Delta_i \right] \tag{M7}
$$

*Derivation.* (M3h) is (D1) with $D_e \Psi = (\beta_e \Psi_0 + \ell_e \cdot \tilde\psi,\; \beta_e \tilde\psi)$. Summing over $e$ and using (S) gives (M4). By (S) the generator of (D3) is diagonal, $\dot\Psi_0 = -\tfrac12 \lVert\beta\rVert^2 \Psi_0$ and $\dot{\tilde\psi}_j = -\big(\omega_j + \tfrac12 \lVert\beta\rVert^2\big) \tilde\psi_j$, so the ratio $\psi_j = \tilde\psi_j/\Psi_0$ obeys (M2). (D2) gives $(\Psi_0, \tilde\psi) \leftarrow (\beta_e \Psi_0 + \ell_e \cdot \tilde\psi,\; \beta_e \tilde\psi)$, which in the field is the first part of (M6h). (M7) is Lemma 1 with $\lVert\Psi(u)\rVert^2 = e^{-\lVert\beta\rVert^2 u}\, \Psi_0^2\, \big(1 + \lVert\psi(u)\rVert^2\big)$. The jump uses the $p_i$ read at $t_i^-$, before the click.

### 3.3 mimic4: 68 spaces of one mode, one detector each, one copy

**Definition 3 (mimic4).**

- *Spaces.* Every type $e$ has its own space $\mathcal{H}_e = \mathbb{R}^2$ with $\Psi_e = (c_e, x_e)$, the ground and the excited amplitude of emitter $e$. The code stores the ray as an angle, $(c_e, x_e) = (\cos\theta_e, \sin\theta_e)$. The **ratio** $\xi_e = x_e / c_e = \tan\theta_e$ is the counterpart of mimic3's field, and $\xi_e = 0$ is the empty emitter.
- *Memory.* $\tau_e \in [10^{-6}, 100]$ s is learned, one per type. $\omega_e = 1/\tau_e$ and $\gamma_e = 2\omega_e$.
- *Operator.* $L_e = \sqrt{\gamma_e}\, \lvert 0 \rangle\langle 1 \rvert$ on $\mathcal{H}_e$, that is $L_e (c_e, x_e) = (\sqrt{\gamma_e}\, x_e,\, 0)$. It does not act on any other emitter.
- *Reference.* $\beta_e > 0$ is learned, one per type, without a constraint. $q_e = 2\beta_e / \sqrt{\gamma_e} = \beta_e \sqrt{2\tau_e}$.
- *Copies.* $s = 1$.
- *Feedback tables.* $A, C \in \mathbb{R}^{68 \times 68}$ are learned.
- *The factor* $\kappa$ multiplies the generator of every emitter (the rate and the right-hand side of (D3)), where mimic3 multiplies the rate alone.

The joint state is the list $(\Psi_1, \dots, \Psi_{68})$. Every $D_e$ acts on one entry, so (D1) to (D3) apply entry by entry:

$$
\lambda_e = \kappa\, \frac{(\beta_e c_e + \sqrt{\gamma_e}\, x_e)^2 + \beta_e^2 x_e^2}{c_e^2 + x_e^2} = \kappa \left[ \beta_e^2 + \frac{\gamma_e\, \xi_e (\xi_e + q_e)}{1 + \xi_e^2} \right] \tag{N1}
$$

$$
x_e(u) = x_e\, e^{-\kappa \omega_e u}, \qquad c_e(u) = c_e - q_e \big( 1 - e^{-\kappa \omega_e u} \big)\, x_e \tag{N3}
$$

$$
\text{at arrival } i: \qquad (c_{e_i}, x_{e_i}) \leftarrow \big( \beta_{e_i} c_{e_i} + \sqrt{\gamma_{e_i}}\, x_{e_i},\; \beta_{e_i} x_{e_i} \big), \qquad \text{then} \qquad x_j \leftarrow x_j + k_j c_j \;\text{ for all } j \tag{N5, N6}
$$

$$
k = G^{(4)}(t_i) \big( \mathbf{1}_{e_i} - p_i \big), \qquad G^{(4)}(t_i) = A^\top + \mathrm{diag}\big(b(t_i)\big)\, C^\top \in \mathbb{R}^{68 \times 68}
$$

$$
\Lambda_i = \sum_e \left[ \kappa\, \beta_e^2 \Delta_i - \log \frac{c_e(\Delta_i)^2 + x_e(\Delta_i)^2}{c_e^2 + x_e^2} \right] \tag{N4}
$$

*Derivation.* (N1) is (D1) with $D_e \Psi_e = (\beta_e c_e + \sqrt{\gamma_e}\, x_e,\; \beta_e x_e)$; the second form follows from $2\beta_e \sqrt{\gamma_e} = \gamma_e q_e$. On $\mathcal{H}_e$ the generator of (D3) is $-\beta_e L_e - \tfrac12 L_e^\top L_e - \tfrac12 \beta_e^2$, that is $\dot c_e = -\beta_e \sqrt{\gamma_e}\, x_e - \tfrac12 \beta_e^2 c_e$ and $\dot x_e = -\big(\omega_e + \tfrac12 \beta_e^2\big) x_e$. Without the common factor $e^{-\beta_e^2 u/2}$ the solution is (N3) at $\kappa = 1$, because $\beta_e \sqrt{\gamma_e} / \omega_e = q_e$. (N5) is (D2), and (N4) is Lemma 1 for each emitter.

### 3.4 The two models in ratio coordinates

In the coordinates $\psi \in \mathbb{R}^{18}$ and $\xi \in \mathbb{R}^{68}$ every rule of one model has its counterpart in the other.

| | mimic3 | mimic4 |
|---|---|---|
| spaces | one, $\mathbb{R}^{1+18}$ | 68, each $\mathbb{R}^{1+1}$ |
| $L_e$ | $\lvert 0 \rangle\langle \ell_e \rvert$ on the common space | $\sqrt{\gamma_e}\, \lvert 0 \rangle\langle 1 \rvert$ on its own space |
| $\sum_e \beta_e L_e$ | 0 (balanced) | $\beta_e \sqrt{\gamma_e} \ne 0$ in every space |
| copies | $s$, learned | 1 |
| rate over $\kappa s$ or $\kappa$ | $\dfrac{(\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 \lVert\psi\rVert^2}{1 + \lVert\psi\rVert^2}$ | $\dfrac{(\beta_e + \sqrt{\gamma_e}\, \xi_e)^2 + \beta_e^2 \xi_e^2}{1 + \xi_e^2}$ |
| between arrivals | $\dot\psi_j = -\omega_j \psi_j$ | $\dot\xi_e = -\kappa\, \omega_e\, \xi_e (1 - q_e \xi_e)$ |
| click of type $e$ | $\psi \leftarrow \dfrac{\psi}{1 + \ell_e \cdot \psi / \beta_e}$ | $\xi_e \leftarrow \dfrac{\xi_e}{1 + \sqrt{\gamma_e}\, \xi_e / \beta_e}$, the others stay |
| feedback | $\psi \leftarrow \psi + G^{(3)} (\mathbf{1}_e - p)$ | $\xi \leftarrow \xi + G^{(4)} (\mathbf{1}_e - p)$ |
| $\kappa$ | factor of the rate | factor of the rate and of $\omega_e$ |

One emitter of mimic4 is the mimic3 system with a single mode, analyser $\ell_e = \sqrt{\gamma_e}$, gain 1, and no balance. mimic4 is 68 such systems that meet only in the feedback.

## 4. The six rows

### 4.1 State

**Proposition 1.**

(a) In mimic3 the 68 rates are functions of one vector, $\lambda_e(t) = \kappa\, s\, \rho_e(\psi(t))$ with $\psi \in \mathbb{R}^{18}$. The Jacobian of the rates with respect to the state is a $68 \times 18$ matrix with rows

$$
\frac{\partial \lambda_e}{\partial \psi} = \frac{2 \kappa s}{1 + \lVert\psi\rVert^2} \Big[ (\beta_e + \ell_e \cdot \psi)\, \ell_e + \big(\beta_e^2 - \rho_e(\psi)\big)\, \psi \Big], \qquad \frac{\partial \lambda}{\partial \psi}\Big|_{\psi = 0} = 2 \kappa s\; \mathrm{diag}(\beta)\, Q\, \mathrm{diag}(\sqrt\gamma),
$$

of rank 18 at the empty field when no $\beta_e$ is zero. A change of one mode $\psi_j$ changes the rate of every type $e$ with $Q_{ej} \ne 0$, and the vector of 68 rates can move in at most 18 independent directions.

(b) In mimic4 the rate of type $e$ is a function of the state of emitter $e$ alone,

$$
\lambda_e = \kappa \big[ \beta_e^2 + \tfrac12 \gamma_e + w_e \sin(2\theta_e - \varphi_e) \big], \qquad w_e = \sqrt{\tfrac14 \gamma_e^2 + \beta_e^2 \gamma_e}, \quad \tan\varphi_e = 1/q_e,
$$

so the Jacobian is the $68 \times 68$ diagonal matrix $\partial \lambda_e / \partial \theta_{e'} = 2 \kappa\, w_e \cos(2\theta_e - \varphi_e)\, \delta_{ee'}$. The 68 rates move independently of each other.

*Proof.* (a) Write $\rho_e = N_e / (1 + E)$ with $N_e = (\beta_e + \ell_e \cdot \psi)^2 + \beta_e^2 E$ and $E = \lVert\psi\rVert^2$. Then $\nabla N_e = 2(\beta_e + \ell_e \cdot \psi)\ell_e + 2\beta_e^2 \psi$ and $\nabla E = 2\psi$, and $\nabla \rho_e = (\nabla N_e - \rho_e \nabla E)/(1 + E)$. At $\psi = 0$ the row is $2 \kappa s \beta_e \ell_e$, and $\mathrm{diag}(\beta)\, Q\, \mathrm{diag}(\sqrt\gamma)$ has the rank of $Q$ when $\mathrm{diag}(\beta)$ is invertible. (b) With $(c_e, x_e) = (\cos\theta_e, \sin\theta_e)$, (N1) is $\beta_e^2 + \gamma_e \sin^2\theta_e + 2\beta_e \sqrt{\gamma_e} \sin\theta_e \cos\theta_e = \beta_e^2 + \tfrac12\gamma_e - \tfrac12\gamma_e \cos 2\theta_e + \beta_e \sqrt{\gamma_e} \sin 2\theta_e$, and the last two terms are $w_e \sin(2\theta_e - \varphi_e)$ with $w_e \cos\varphi_e = \beta_e \sqrt{\gamma_e}$ and $w_e \sin\varphi_e = \tfrac12 \gamma_e$. No $\theta_{e'}$ with $e' \ne e$ occurs. $\square$

mimic3 has 18 state variables for 68 rates, and mimic4 has 68.

### 4.2 Memories

**Proposition 2.** Let $u$ be the time since the last arrival.

(a) In mimic3 every mode decays with its own constant rate, $\psi_j(u) = \psi_j e^{-\omega_j u}$, and the rate of every type is built from the same nine functions $e^{-u/\tau_j}$:

$$
\lambda_e(u) = \kappa\, s\, \frac{\big( \beta_e + \sum_j Q_{ej} \sqrt{\gamma_j}\, \psi_j e^{-\omega_j u} \big)^2 + \beta_e^2 E(u)}{1 + E(u)}, \qquad E(u) = \sum_j \psi_j^2 e^{-2\omega_j u}.
$$

No parameter of the model changes a $\tau_j$. The total rate never rises inside a gap.

(b) In mimic4 the ratio of emitter $e$ obeys $\dot\xi_e = -\kappa\, \omega_e\, \xi_e (1 - q_e \xi_e)$, with the solution

$$
\xi_e(u) = \frac{\xi_e\, e^{-\kappa \omega_e u}}{1 - q_e \xi_e \big( 1 - e^{-\kappa \omega_e u} \big)} .
$$

The rate of type $e$ is a function of the single quantity $e^{-\kappa u / \tau_e}$, and $\tau_e$ is a learned parameter of that type. The rate of a type, and the total rate, can rise inside a gap.

*Proof.* (a) Set $\varepsilon_j(u) = \psi_j^2 e^{-2\omega_j u}$, $E = \sum_j \varepsilon_j$ and $E_\gamma = \sum_j \gamma_j \varepsilon_j$. Then $\dot\varepsilon_j = -\gamma_j \varepsilon_j$, so $\dot E = -E_\gamma$ and $\dot E_\gamma = -\sum_j \gamma_j^2 \varepsilon_j$, and by (M4)

$$
\frac{d}{du} \frac{\lambda}{\kappa s} = \frac{d}{du} \frac{E_\gamma}{1 + E} = \frac{-\big(\sum_j \gamma_j^2 \varepsilon_j\big)(1 + E) + E_\gamma^2}{(1 + E)^2} \le 0,
$$

since $E_\gamma^2 \le \big(\sum_j \gamma_j^2 \varepsilon_j\big) E$ by the Cauchy-Schwarz inequality. (b) From (N3), $\dot c_e = -\kappa \omega_e q_e x_e$ and $\dot x_e = -\kappa \omega_e x_e$, so $\dot\xi_e = (\dot x_e c_e - x_e \dot c_e)/c_e^2 = -\kappa \omega_e \xi_e + \kappa \omega_e q_e \xi_e^2$. With $w = 1/\xi_e$ this is the linear equation $\dot w = \kappa \omega_e (w - q_e)$, which gives the solution. By (N1) the rate lies below $\kappa \beta_e^2$ exactly when $-q_e < \xi_e < 0$. For such a state $\xi_e$ increases to 0, so the rate of type $e$ ends at $\kappa \beta_e^2$, above its value at the start of the gap. If every emitter is in such a state the total rate ends above its starting value. $\square$

The equation of (b) has two rest points. $\xi_e = 0$ (the empty emitter) attracts. $\xi_e = 1/q_e$ repels: on that ray the emitter does not relax without a click. A ratio above $1/q_e$ grows, passes through infinity (where $c_e = 0$) at $e^{-\kappa \omega_e u} = 1 - 1/(q_e \xi_e)$, and returns to 0 from below. This is why the code stores an angle.

What the fit can adjust differs accordingly. In mimic3 the time scales are given, and the fit sets how much each type reads from each of them ($Q$) and how much each arrival writes into each of them ($A$, $C$). In mimic4 the fit sets the time scale of each type, and there is one per type. At the starting values of the BTC run the 68 memories lie between 0.20 s and 100 s with median 1.95 s.

### 4.3 Gain

**Proposition 3.**

(a) *The gain is a number of copies.* Take $s$ copies of the mimic3 system, all in the state $\Psi$, and pool the clicks by detector label. Before a click the rate of label $e$ is $s\, \rho_e(\Psi)$ and the probability of no click in a gap is the $s$-th power of one copy's, so the compensator is $s$ times one copy's. These are (M3h) and (M7). After a click of label $e$ the pooled rate of label $e''$ is $\rho_{e''}(D_e \Psi) + (s - 1)\, \rho_{e''}(\Psi)$, because one copy clicked. mimic3 uses $s\, \rho_{e''}(D_e \Psi)$.

(b) *Range of the rates in mimic3.* With $q_e = 2 \lvert\beta_e\rvert / \lVert\ell_e\rVert$ and $\lVert\ell_e\rVert^2 = \sum_j Q_{ej}^2 \gamma_j$,

$$
\kappa\, s\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} - q_e^{-1} \Big)^2 \le \lambda_e \le \kappa\, s\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} + q_e^{-1} \Big)^2, \qquad \kappa s \lVert\beta\rVert^2 \le \lambda < \kappa s \big( \gamma_{\max} + \lVert\beta\rVert^2 \big),
$$

with $\gamma_{\max} = 2 \times 10^6$ per second.

(c) *Range of the rates in mimic4.* With $q_e = 2\beta_e/\sqrt{\gamma_e}$,

$$
\lambda_e^\pm = \kappa \big[ \beta_e^2 + \tfrac12 \gamma_e \pm w_e \big] = \kappa\, \beta_e^2 \Big( \sqrt{1 + q_e^{-2}} \pm q_e^{-1} \Big)^2, \qquad \lambda_e^- \le \lambda_e \le \lambda_e^+, \qquad \lambda_e^+ \lambda_e^- = (\kappa \beta_e^2)^2,
$$

and $\lambda \le \sum_e \lambda_e^+$. At the upper end of its band an emitter emits, in one memory time $\tau_e/\kappa$,

$$
\big( \lambda_e^+ - \kappa \beta_e^2 \big)\, \frac{\tau_e}{\kappa} = 1 + \sqrt{1 + q_e^2}
$$

arrivals more than its reference alone.

*Proof.* (a) For a product of $s$ equal states the copies are independent, which gives the rate and the survival probability. A click of label $e$ applies $D_e$ to one copy and leaves the others, and the rate of label $e''$ is again a sum over copies. (b) The band of a type is Lemma 2 with $v = \ell_e$. For the total, (M4) with $0 \le \sum_j \gamma_j \psi_j^2 < \gamma_{\max} (1 + \lVert\psi\rVert^2)$. (c) Lemma 2 with $\lVert v \rVert^2 = \gamma_e$, or directly Proposition 1(b). For the last formula, $\lambda_e^+ - \kappa\beta_e^2 = \kappa \big[ \tfrac12\gamma_e + \sqrt{\tfrac14\gamma_e^2 + \beta_e^2 \gamma_e} \big]$ and $\tau_e = 2/\gamma_e$, so the product is $1 + \sqrt{1 + 4\beta_e^2/\gamma_e}$. $\square$

The two ranges have the same form, and what separates them is the factor $s$ and the size of $\gamma$. In mimic3 every type reads the 1 µs modes, so $\lVert\ell_e\rVert^2$ is large (between $5.0 \times 10^3$ and $2.7 \times 10^5$ per second at the starting values of the BTC run, with $\sum_e \lVert\ell_e\rVert^2 = \sum_j \gamma_j = 4.4 \times 10^6$ per second), and the band is multiplied by $s$. At the starting values of the BTC run ($s = 1{,}269$, reference rate $s \lVert\beta\rVert^2 = 30.84$ per second) the upper ends of the 68 type bands lie between $6.3 \times 10^6$ and $3.4 \times 10^8$ per second and the ceiling of the total is $2.54 \times 10^9$ per second. The bound exists and never binds. In mimic4 the band of a type is set by its own two numbers $\beta_e$ and $\tau_e$. At the starting values of the BTC run ($\sum_e \beta_e^2 = 45.66$ per second) the upper ends are 4.00 to 4.33 times the reference rate of the type, between 0.034 and 17.8 per second, and they sum to 182.7 per second. The lower ends sum to 11.4 per second. The data rate is 51.41 per second.

The last formula of (c) states the limit in arrivals. The factor by which a type can rise above its reference rate is $\lambda_e^+ / (\kappa\beta_e^2) = \big( \sqrt{1 + q_e^{-2}} + q_e^{-1} \big)^2$, which is large only for small $q_e$, and the number of extra arrivals it can then emit in one memory time is $1 + \sqrt{1 + q_e^2}$, which is large only for large $q_e$. At the BTC starting values this number is 2.60 to 2.67. A rise by a factor of 100 needs $q_e = 0.20$, that is a memory of 2% of the type's reference inter-arrival time, and yields 2.02 extra arrivals per memory time. In mimic3 one excited mode $j$ adds less than $\kappa s \gamma_j$ to the rate, that is up to $2 \kappa s$ arrivals per memory time for every memory from 1 µs to 100 s: 806 to 1,068 for the gains fitted on BTC.

The fitted gains of the three BTC seeds are 492, 534 and 403. On ETH they are 256, 268 and 272, and on SOL 272, 253 and 253 (test-day lines of the report, section 6.6).

### 4.4 After an arrival

**Proposition 4.** Let an arrival of type $e$ find the state $\psi$ (mimic3) or $\xi$ (mimic4), and let $p$ be the type distribution there. The arrival changes the state by

$$
\text{mimic3:} \qquad \psi^+ - \psi = -\frac{r}{1 + r}\, \psi \; + \; G^{(3)} \big( \mathbf{1}_e - p \big), \qquad r = \frac{\ell_e \cdot \psi}{\beta_e},
$$

$$
\text{mimic4:} \qquad \xi^+ - \xi = -\frac{2\, \xi_e^2}{q_e + 2\, \xi_e}\, \mathbf{1}_e \; + \; G^{(4)} \big( \mathbf{1}_e - p \big).
$$

The first term is the click and the second the feedback.

(a) In mimic3 the click is a multiple of the whole state vector. All 18 modes are multiplied by the same factor $f = 1/(1 + r)$, the direction $\psi / \lVert\psi\rVert$ is kept up to its sign, and the rate of every type $e''$ changes to

$$
\lambda_{e''} = \kappa\, s\, \frac{\big( \beta_{e''} + f\, \ell_{e''} \cdot \psi \big)^2 + \beta_{e''}^2 f^2 \lVert\psi\rVert^2}{1 + f^2 \lVert\psi\rVert^2} .
$$

(b) In mimic4 the click is a multiple of $\mathbf{1}_e$. It changes the ratio of emitter $e$ and no other, so it leaves $\lambda_{e''}$ unchanged for every $e'' \ne e$. For a small ratio the click changes $\xi_e$ by $-2\xi_e^2/q_e$, which is of second order.

(c) Measured against $s$ copies of which one clicked (Proposition 3a), the click of mimic3 changes every rate by $s$ times as much: $s\, \rho_{e''}(D_e\Psi) - s\, \rho_{e''}(\Psi)$ in place of $\rho_{e''}(D_e\Psi) - \rho_{e''}(\Psi)$. In mimic4 there is one copy and the click is the exact one.

*Proof.* The two displayed lines are (M6h) with (M6, M6c) and (N5) with (N6) in ratio coordinates: $\psi/(1+r) - \psi = -\frac{r}{1+r}\psi$, and $\xi_e / (1 + 2\xi_e/q_e) - \xi_e = -2\xi_e^2/(q_e + 2\xi_e)$, using $\sqrt{\gamma_e}/\beta_e = 2/q_e$. In (N6) the kick $x_j \leftarrow x_j + k_j c_j$ adds $k_j$ to $x_j / c_j$. (a) follows by putting $f\psi$ into (M3h), (b) from Proposition 1(b), (c) from Proposition 3(a). $\square$

The click of mimic3 has one degree of freedom, the factor $f$. It shrinks the field when the field adds to the reference of the arriving type ($r > 0$), enlarges it when the field works against that reference ($-1 < r < 0$), and reverses the sign of every mode beyond the cancellation ($r < -1$). It cannot change the mix of the 18 modes.

The fitted models show the sizes of the two clicks (teacher-forced diagnostics on the test day, from the report of section 6.6). Over the nine mimic3 checkpoints the geometric mean of $\lvert f \rvert$ was 0.10 to 0.18, $f$ was negative at 28 to 42% of the arrivals, and the click removed 34 to 211 stored arrivals per arrival while the jump added 35 to 212. Divided by the gain, the click removed 0.13 to 0.43 stored arrivals per copy, which is the size of one emitter's click, and the model applies it to all $s$ copies. Over the nine mimic4 checkpoints the click changed the ratio of the arriving type's emitter by a factor of geometric mean size 0.32 to 0.62, negative at 14 to 35% of the arrivals. It changed the stored arrivals by $+0.55$ to $+1.92$ per arrival, and the kicks changed them by $-0.16$ to $-1.62$.

### 4.5 Link between types

Define the response of type $e$ to an arrival of type $e'$ as the difference between the rate of $e$ at lag $u$ after the arrival and its rate at the same time had no arrival occurred, both without further arrivals.

**Proposition 5.**

(a) *mimic3 has two routes.* Without any feedback ($A = C = 0$) and with a field $\psi \ne 0$, an arrival of type $e'$ changes the rate of type $e \ne e'$ through the click: the field at lag $u$ is $f_{e'}\, e^{-\omega u} \odot \psi$ in place of $e^{-\omega u} \odot \psi$, with $f_{e'} = 1/(1 + \ell_{e'} \cdot \psi/\beta_{e'})$. This route has no learned table and carries one number per arriving type. The second route is the jump. From the empty field and to first order in the jump, the $68 \times 68$ matrix of responses is

$$
H^{(3)}(u) = 2 \kappa s\; \mathrm{diag}(\beta)\; Q\; \mathrm{diag}\big( \sqrt{\gamma_j}\, e^{-\omega_j u} \big)\; G^{(3)}\; \big( I - p^0 \mathbf{1}^\top \big), \qquad p^0_e = \beta_e^2 / \lVert\beta\rVert^2,
$$

with entries $H^{(3)}_{ee'}(u) = 2 \kappa s \beta_e \sum_j Q_{ej} \sqrt{\gamma_j}\, e^{-\omega_j u}\, \big[ G^{(3)} (\mathbf{1}_{e'} - p^0) \big]_j$. Its rank is at most 18 at every lag, and its columns sum to zero, $\mathbf{1}^\top H^{(3)}(u) = 0$.

(b) *mimic4 has one route.* Without feedback the response of type $e$ to an arrival of type $e' \ne e$ is exactly zero for every state and every lag, and the 68 types are independent processes. With feedback the response of $e \ne e'$ is exactly the response of emitter $e$ to the single number $k_e = \big[ G^{(4)} (\mathbf{1}_{e'} - p) \big]_e$ added to its ratio. From the empty state and to first order,

$$
H^{(4)}(u) = 2 \kappa\; \mathrm{diag}\big( \beta_e \sqrt{\gamma_e}\, e^{-\kappa \omega_e u} \big)\; G^{(4)}\; \big( I - p^0 \mathbf{1}^\top \big), \qquad p^0_e = \beta_e^2 \Big/ \sum_{e''} \beta_{e''}^2,
$$

with entries $H^{(4)}_{ee'}(u) = 2 \kappa \beta_e \sqrt{\gamma_e}\, e^{-\kappa \omega_e u}\, \big[ G^{(4)} (\mathbf{1}_{e'} - p^0) \big]_e$. Its rank is at most 67, and its columns do not sum to zero in general.

*Proof.* (a) The first statement is Proposition 4(a) followed by (M2). For the second, at $\psi = 0$ the click factor is 1, so the field after the arrival is $g = G^{(3)}(\mathbf{1}_{e'} - p^0)$ and at lag $u$ it is $g_j e^{-\omega_j u}$. By (M3h), $\lambda_e - \kappa s \beta_e^2 = \kappa s \big[ (\ell_e \cdot \psi)^2 + 2\beta_e \ell_e \cdot \psi \big]/(1 + \lVert\psi\rVert^2) = 2 \kappa s \beta_e\, \ell_e \cdot \psi + O(\lVert g \rVert^2)$. The matrix has the factor $Q$ with 18 columns, which bounds the rank. The column sums vanish because $\sum_e \beta_e \ell_e = 0$. (b) By Proposition 4(b) the click of $e'$ does not change emitter $e$, and by Proposition 1(b) the rate of $e$ reads nothing else, which gives the first two statements. At the empty state the click of $e'$ leaves $\xi_{e'} = 0$, the kick gives $\xi = k$, and by Proposition 2(b) $\xi_e(u) = k_e e^{-\kappa \omega_e u} + O(k_e^2)$. By (N1), $\lambda_e - \kappa\beta_e^2 = \kappa \gamma_e q_e \xi_e + O(\xi_e^2)$ and $\gamma_e q_e = 2\beta_e \sqrt{\gamma_e}$. The matrix $I - p^0 \mathbf{1}^\top$ has the null vector $p^0$ and rank 67. $\square$

Three differences can be read off the two matrices.

- *Over time.* A response of mimic3 is a mix of the nine exponentials $e^{-u/\tau_j}$, and the mix depends on both types. A response of mimic4 is the one exponential $e^{-\kappa u/\tau_e}$ of the receiving type, whichever type arrived.
- *Across types.* The $68 \times 68$ pattern of mimic3 passes through 18 modes. It is produced by 2,448 numbers ($Q$, $A$, $C$) and has rank at most 18, and fewer modes carry it as the lag grows, since a mode with $\tau_j \ll u$ has decayed. The pattern of mimic4 has two free numbers for every ordered pair of types (9,248 in $A$ and $C$) and loses only the one direction that the centring removes.
- *The total rate.* In mimic3 the first-order responses to an arrival sum to zero over the receiving types: to first order an arrival moves rate between types, and the total rate responds at second order, through $\lVert\psi\rVert^2$ in (M4). In mimic4 the total responds at first order.

### 4.6 $\kappa$ in rollouts

**Proposition 6.**

(a) In mimic3, $\kappa$ occurs only in the product $\kappa s$: in (M3h), (M4) and (M7), and nowhere in (M2) or in the arrival map. mimic3 with gain $s$ and factor $\kappa$ is the same process as mimic3 with gain $\kappa s$ and factor 1. For a given sequence of arrivals the field does not depend on $\kappa$, and every rate and every compensator is multiplied by $\kappa$.

(b) In mimic4, for given kick sizes $b(t_i)$, the model with factor $\kappa$ is the model with factor 1 in the time unit $1/\kappa$:

1. the state after a gap $\Delta$ at factor $\kappa$ is the state after a gap $\kappa\Delta$ at factor 1, the rates are $\kappa$ times the rates there, the type distribution is the same, and the compensators are equal;
2. the density of a stretch of $N$ arrivals satisfies $f_\kappa(t_1, \dots, t_N; e_1, \dots, e_N) = \kappa^N f_1(\kappa t_1, \dots, \kappa t_N; e_1, \dots, e_N)$, so the counting process satisfies $N_\kappa(t) \overset{d}{=} N_1(\kappa t)$;
3. the model with factor $\kappa$ is the model with factor 1 and the parameters $\tau_e/\kappa$ and $\sqrt\kappa\, \beta_e$; $q_e$, the click and the kicks do not change.

*Proof.* (a) By inspection of Definition 2. (b) (N3) contains $\kappa$ only in the product $\kappa u$, and (N1) and the reference term of (N4) carry the factor $\kappa$. The click (N5) depends on $\sqrt{\gamma_e}/\beta_e = 2/q_e$ and the kick (N6) on $p_i$, a ratio of rates, and neither contains $\kappa$. Statement 1 follows by induction over the arrivals. For statement 2, the density is $\prod_i \lambda_{e_i}(t_i^-) \exp(-\sum_i \Lambda_i)$, and by statement 1 each factor $\lambda_{e_i}$ at factor $\kappa$ is $\kappa$ times its value at factor 1 on the stretched times while the exponent is the same. For statement 3, replacing $\tau_e$ by $\tau_e/\kappa$ and $\beta_e$ by $\sqrt\kappa\beta_e$ multiplies $\omega_e$, $\gamma_e$ and $\beta_e^2$ by $\kappa$ and leaves $q_e$. $\square$

The two factors therefore calibrate different things. In mimic3 a calibrated $\kappa$ changes the number of copies and keeps every memory, so a product of a rate and a memory, such as the number of arrivals within $\tau_j$, changes by $\kappa$. In mimic4 a calibrated $\kappa$ changes the unit of time and nothing else: the statistics of counts in windows of length $w$ at factor $\kappa$ are those of windows of length $\kappa w$ at factor 1, every memory becomes $\tau_e/\kappa$, and the ratios $\lambda_e^\pm/(\kappa\beta_e^2)$ of Proposition 3(c), the type shares and the number of arrivals stored per arrival stay as they are.

Statement (b) holds for given kick sizes. In a rollout the backbone reads the gaps as they are, so the kick sizes $b(t_i)$ are not rescaled with the clock. The identity is exact for the part of the feedback that comes from $A$, and for the part that comes from $C$ it holds up to the dependence of $b$ on the unit of time.

## 5. Four choices behind the six rows

| choice | mimic3 | mimic4 | rows that follow |
|---|---|---|---|
| where the $L_e$ act | all on one space of 18 modes | each on its own space of one mode | state; after an arrival; link between types; that a type has one decay rate |
| number of copies | $s$, learned | 1 | gain; the size of the click |
| the decay rates | constants | learned | memories |
| what $\kappa$ multiplies | the rate | the generator | $\kappa$ in rollouts |

The first choice also decides the balance of the references. With more detectors than modes in one space, $\sum_e \beta_e \ell_e = 0$ can hold, and then the references drop out of the flow and of the total rate. With one detector per one-mode space the same condition would read $\beta_e \sqrt{\gamma_e} = 0$. This is the origin of the term $-q_e(1 - e^{-\kappa\omega_e u})\, x_e$ in (N3), of the non-linear flow in Proposition 2(b), and of a total rate that can rise inside a gap.

## 6. Performance in the common run: prediction and simulated stylized facts

The propositions say how the two models differ. This section reports how the two fitted models performed in the one run that trained both in the same setting. All numbers come from copies of the cluster's result files (section 6.6).

### 6.1 The run and the two kinds of metric

Both models were trained on Coinbase BTC, ETH and SOL, 7 days from 2026-10-08, split by whole days: 8 to 12 Oct for training, 13 Oct for validation, 14 Oct for testing. The vocabulary of 68 types, the backbone, the loss, the optimiser, the 12 epochs and the three training seeds per coin are the same for both models, and each task uses its checkpoint with the lowest validation loss. The runs are `experiments/mimic3_7d` (finished 2026-12-03) and `experiments/mimic4_7d` (finished 2026-12-05).

- **Prediction** scores the test day in stream order with the state carried from its first arrival, at $\kappa = 1$. Every arrival is scored given the real arrivals before it.
- **Simulation** lets the model run on its own. For every checkpoint $\kappa$ is first calibrated so that simulated streams have the arrival rate of the validation day. Three rollout seeds then draw 32 sequences of 600 s each, after a burn-in of 900 s, by Ogata thinning. The real side is the test day cut into consecutive pieces of 600 s (108 for BTC, 124 for ETH, 143 for SOL, that is 18.0, 20.7 and 23.8 hours). Every fact is computed inside the 600 s sequences on both sides, in buckets of 1 s.

A model cell of the tables reads "mean (lowest to highest)". For prediction the mean and the range are over the three training seeds. For the stylized facts every checkpoint is first averaged over its three rollout seeds, and the mean and the range are over the checkpoints. On ETH mimic3 has two checkpoints with rollouts, because the calibration of seed 2 failed.

### 6.2 Prediction on the test day

- *NLL per arrival.* The negative log-likelihood of the test day divided by its number of arrivals, in nats. Lower is better. It is the sum of the time part, the mean of $-\log \lambda(t_i^-) + \Lambda_i$, and the type part, the mean of $-\log p_i(e_i)$.
- *Type accuracy.* The share of arrivals whose scored type is the type with the highest rate at $t_i^-$.
- *KS distance of the rescaled gaps.* The Kolmogorov-Smirnov distance between the distribution of the $\Lambda_i$ and the unit exponential, which is their law under a correct model. Zero is best.
- *Mean rescaled gap.* The mean of the $\Lambda_i$, which is 1 under a correct model.
- *Error of the expected gap.* The mean absolute difference between the gap the model expects and the gap observed, in seconds.

| metric | model | BTC | ETH | SOL |
|---|---|---|---|---|
| NLL per arrival | mimic3 | -1.042 (-1.153 to -0.972) | -0.790 (-0.850 to -0.706) | -0.839 (-0.890 to -0.790) |
|  | mimic4 | -0.056 (-0.168 to 0.031) | 0.333 (0.307 to 0.359) | 0.575 (0.493 to 0.641) |
| time part | mimic3 | -4.447 (-4.483 to -4.421) | -4.443 (-4.469 to -4.415) | -4.146 (-4.157 to -4.138) |
|  | mimic4 | -3.661 (-3.987 to -3.441) | -3.245 (-3.326 to -3.169) | -3.011 (-3.242 to -2.880) |
| type part | mimic3 | 3.405 (3.330 to 3.448) | 3.653 (3.618 to 3.709) | 3.307 (3.252 to 3.348) |
|  | mimic4 | 3.604 (3.472 to 3.819) | 3.578 (3.528 to 3.633) | 3.585 (3.499 to 3.735) |
| type accuracy | mimic3 | 0.165 (0.145 to 0.175) | 0.104 (0.091 to 0.121) | 0.202 (0.192 to 0.208) |
|  | mimic4 | 0.121 (0.109 to 0.137) | 0.100 (0.090 to 0.117) | 0.131 (0.107 to 0.154) |
| KS distance of the rescaled gaps | mimic3 | 0.065 (0.063 to 0.067) | 0.058 (0.032 to 0.110) | 0.057 (0.051 to 0.063) |
|  | mimic4 | 0.449 (0.320 to 0.533) | 0.557 (0.533 to 0.585) | 0.583 (0.521 to 0.620) |
| mean rescaled gap | mimic3 | 0.948 (0.946 to 0.950) | 0.965 (0.847 to 1.062) | 0.963 (0.945 to 0.974) |
|  | mimic4 | 0.930 (0.888 to 1.002) | 0.965 (0.896 to 1.010) | 0.772 (0.723 to 0.808) |
| error of the expected gap (s) | mimic3 | 0.0216 (0.0209 to 0.0223) | 0.0266 (0.0239 to 0.0305) | 0.0434 (0.0428 to 0.0440) |
|  | mimic4 | 0.0221 (0.0208 to 0.0230) | 0.0258 (0.0246 to 0.0274) | 0.0416 (0.0408 to 0.0427) |

| mimic4 minus mimic3 | BTC | ETH | SOL |
|---|---|---|---|
| NLL per arrival | +0.986 | +1.123 | +1.414 |
| time part | +0.786 | +1.198 | +1.135 |
| type part | +0.199 | -0.075 | +0.278 |

| reference: Poisson process at the rate of the test day | BTC | ETH | SOL |
|---|---|---|---|
| arrivals per second on the test day | 62.15 | 54.65 | 37.54 |
| time part of its NLL, 1 - log(rate) | -3.130 | -3.001 | -2.625 |
| mimic3 time part below it by | 1.317 | 1.442 | 1.521 |
| mimic4 time part below it by | 0.531 | 0.244 | 0.386 |

The last table is a yardstick computed for this note: a Poisson process with the constant rate $\bar\lambda$ of the test day has the time part $1 - \log \bar\lambda$. Its rate is that of the whole test day, which differs a little from the rate of the 600 s pieces in section 6.3 (62.15 against 64.2 per second on BTC).

mimic3 predicts better on every coin, by 0.99 (BTC), 1.12 (ETH) and 1.41 (SOL) nats per arrival, and the ranges over the seeds do not overlap. The difference lies in the timing. The time part of mimic3 is lower by 0.79, 1.20 and 1.14 nats, and against the Poisson yardstick mimic3 gains 1.32 to 1.52 nats where mimic4 gains 0.24 to 0.53. The KS distance agrees: 0.06 for mimic3 on every coin and 0.45 to 0.58 for mimic4. In the type part mimic3 is lower by 0.20 on BTC and 0.28 on SOL. On ETH mimic4 is lower by 0.075 and the ranges overlap. The type accuracy of mimic3 is higher on BTC (0.165 against 0.121) and SOL (0.202 against 0.131) and equal within the ranges on ETH (0.104 against 0.100). The error of the expected gap does not separate the models (within 5% of each other on every coin).

### 6.3 Simulated streams: the stylized facts

A rollout carries types and times and no prices, so the return of a bucket is replaced by a proxy. $r_t$ is the number of price-moving arrivals that push the price up in bucket $t$ (market orders at the ask, inside-spread orders on the bid) minus the number that push it down (market orders at the bid, inside-spread orders on the ask). The activity $a_t$ is the number of arrivals in the bucket.

- *F0.* Arrivals per second.
- *F1.* Autocorrelation of $r$ at a lag of one bucket, and the mean absolute autocorrelation over lags 1 to 10. White noise of the same length gives 0.0058 for the second.
- *F2.* Hill tail index of $\lvert r \rvert$ on the largest 5% of the values. A larger index means a thinner tail, and Gaussian data give 6.0.
- *F3.* Skewness of $r$.
- *F4.* Excess kurtosis of $r$ summed over blocks of 1, 2, 5, 10, 20 and 50 s.
- *F5.* Fano factor of the number of arrivals in windows of the same six lengths, the variance of the count over its mean. A Poisson process gives 1.
- *F6.* Autocorrelation of $\lvert r \rvert$ at lag 1, and its mean over lags 1 to 10.
- *F7.* Excess kurtosis of $r$ divided by a volatility estimated from the 20 buckets before it.
- *F8.* Exponent $\beta$ of a fit $\mathrm{ACF}(k) \propto k^{-\beta}$ to the autocorrelation of $\lvert r \rvert$. It is defined only when the first five lags lie above the noise band.
- *F9.* Correlation of $r_t$ with $\lvert r_{t+k} \rvert$ at $k = 1$, and its mean over $k = 1$ to 10 (leverage).
- *F10.* Correlation of $a_t$ with $\lvert r_t \rvert$.
- *F11.* On blocks of five buckets, the correlation of the size of a block's summed return with the summed absolute returns of the next block, minus the correlation in the reverse order.

**BTC** (three checkpoints per model)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 64.2 | 73.6 (70.8 to 76.3) | 73.3 (70.1 to 76.1) |
| F1 ACF of r, lag 1 | 0.263 | 0.037 (0.017 to 0.070) | 0.053 (0.041 to 0.063) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.086 | 0.012 (0.0074 to 0.020) | 0.012 (0.011 to 0.014) |
| F2 Hill index | 2.01 | 4.32 (4.03 to 4.55) | 5.42 (4.68 to 6.36) |
| F3 skewness | 3.01 | -0.0095 (-0.589 to 0.337) | 0.015 (-0.037 to 0.058) |
| F4 excess kurtosis, 1 s | 64.4 | 1.50 (0.972 to 2.35) | 0.251 (0.171 to 0.396) |
| F4 excess kurtosis, 2 s | 42.8 | 0.930 (0.597 to 1.55) | 0.125 (0.088 to 0.186) |
| F4 excess kurtosis, 5 s | 19.9 | 0.497 (0.302 to 0.847) | 0.035 (0.011 to 0.063) |
| F4 excess kurtosis, 10 s | 9.67 | 0.324 (0.117 to 0.534) | -0.014 (-0.023 to -0.0038) |
| F4 excess kurtosis, 20 s | 5.93 | 0.098 (-0.042 to 0.310) | 0.068 (0.049 to 0.103) |
| F4 excess kurtosis, 50 s | 2.87 | 0.0040 (-0.217 to 0.169) | 0.254 (-0.0072 to 0.463) |
| F5 Fano factor, 1 s | 59.1 | 23.3 (15.3 to 38.3) | 1.75 (1.49 to 2.13) |
| F5 Fano factor, 2 s | 78.9 | 31.9 (20.2 to 54.6) | 1.89 (1.60 to 2.32) |
| F5 Fano factor, 5 s | 114.3 | 46.5 (28.5 to 82.5) | 2.04 (1.70 to 2.56) |
| F5 Fano factor, 10 s | 152.0 | 57.8 (34.1 to 104.1) | 2.14 (1.72 to 2.72) |
| F5 Fano factor, 20 s | 204.7 | 69.1 (39.0 to 126.0) | 2.20 (1.77 to 2.83) |
| F5 Fano factor, 50 s | 312.9 | 89.6 (43.4 to 175.7) | 2.29 (1.84 to 3.05) |
| F6 ACF of abs r, lag 1 | 0.249 | 0.068 (0.030 to 0.091) | 0.0075 (0.0044 to 0.0098) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.072 | 0.020 (0.0065 to 0.030) | 0.0012 (0.0007 to 0.0019) |
| F7 excess kurtosis of rescaled r | 74.9 | 1.61 (1.08 to 2.46) | 0.345 (0.258 to 0.507) |
| F8 decay exponent of ACF of abs r | 0.606 | 0.710 (defined in 3 of 9 rollouts) | not defined |
| F9 leverage, lag 1 | 0.080 | -0.010 (-0.075 to 0.025) | -0.0059 (-0.017 to 0.0005) |
| F9 mean leverage, lags 1 to 10 | 0.0069 | -0.0013 (-0.021 to 0.0099) | -0.0016 (-0.0043 to 0.0001) |
| F10 corr(activity, abs r) | 0.644 | 0.401 (0.346 to 0.445) | 0.139 (0.131 to 0.150) |
| F11 time-scale asymmetry | 0.0019 | 0.0055 (-0.0096 to 0.026) | 0.010 (0.0043 to 0.015) |

**ETH** (mimic3 two checkpoints, mimic4 three)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 56.0 | 64.8 (63.1 to 66.4) | 63.4 (62.4 to 65.0) |
| F1 ACF of r, lag 1 | 0.322 | 0.0039 (0.0033 to 0.0045) | 0.041 (0.026 to 0.060) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.125 | 0.0073 (0.0070 to 0.0077) | 0.011 (0.0093 to 0.012) |
| F2 Hill index | 3.23 | 4.22 (4.20 to 4.24) | 5.34 (4.06 to 6.22) |
| F3 skewness | 0.468 | -0.163 (-0.236 to -0.090) | 0.038 (-0.028 to 0.100) |
| F4 excess kurtosis, 1 s | 9.85 | 1.50 (1.42 to 1.57) | 0.217 (0.095 to 0.349) |
| F4 excess kurtosis, 2 s | 5.31 | 1.07 (1.06 to 1.08) | 0.101 (0.050 to 0.149) |
| F4 excess kurtosis, 5 s | 2.34 | 0.594 (0.457 to 0.730) | 0.0032 (-0.022 to 0.028) |
| F4 excess kurtosis, 10 s | 1.75 | 0.469 (0.460 to 0.477) | -0.032 (-0.077 to 0.012) |
| F4 excess kurtosis, 20 s | 1.74 | 0.355 (0.316 to 0.394) | -0.067 (-0.142 to -0.0057) |
| F4 excess kurtosis, 50 s | 1.12 | 0.204 (0.204 to 0.205) | 0.092 (-0.093 to 0.209) |
| F5 Fano factor, 1 s | 49.4 | 33.6 (30.9 to 36.4) | 1.31 (1.27 to 1.36) |
| F5 Fano factor, 2 s | 68.2 | 46.6 (38.0 to 55.3) | 1.38 (1.32 to 1.47) |
| F5 Fano factor, 5 s | 106.6 | 76.1 (49.7 to 102.5) | 1.45 (1.38 to 1.58) |
| F5 Fano factor, 10 s | 154.4 | 116.1 (59.0 to 173.3) | 1.50 (1.40 to 1.69) |
| F5 Fano factor, 20 s | 230.5 | 187.7 (71.6 to 303.8) | 1.54 (1.43 to 1.73) |
| F5 Fano factor, 50 s | 403.1 | 389.1 (102.6 to 675.5) | 1.60 (1.46 to 1.84) |
| F6 ACF of abs r, lag 1 | 0.291 | 0.057 (0.051 to 0.063) | 0.0053 (0.0026 to 0.011) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.113 | 0.028 (0.014 to 0.043) | -0.0009 (-0.0020 to 0.0012) |
| F7 excess kurtosis of rescaled r | 11.2 | 1.49 (1.26 to 1.72) | 0.306 (0.178 to 0.426) |
| F8 decay exponent of ACF of abs r | 0.875 | 0.470 (defined in 4 of 6 rollouts) | not defined |
| F9 leverage, lag 1 | 0.085 | -0.015 (-0.021 to -0.010) | 0.0015 (-0.0051 to 0.010) |
| F9 mean leverage, lags 1 to 10 | 0.042 | -0.0065 (-0.0093 to -0.0037) | -0.0009 (-0.0022 to -0.0001) |
| F10 corr(activity, abs r) | 0.579 | 0.375 (0.352 to 0.398) | 0.099 (0.090 to 0.111) |
| F11 time-scale asymmetry | 0.0072 | -0.0013 (-0.0070 to 0.0043) | -0.0023 (-0.0087 to 0.0060) |

**SOL** (three checkpoints per model)

| fact | real | mimic3 | mimic4 |
|---|---|---|---|
| F0 arrival rate (per s) | 37.5 | 35.7 (35.4 to 36.2) | 34.8 (33.7 to 35.5) |
| F1 ACF of r, lag 1 | 0.160 | 0.0050 (0.0033 to 0.0075) | 0.023 (0.0045 to 0.052) |
| F1 mean abs ACF of r, lags 1 to 10 | 0.086 | 0.0060 (0.0053 to 0.0063) | 0.0072 (0.0059 to 0.0090) |
| F2 Hill index | 2.78 | 3.68 (3.53 to 3.79) | 6.20 (4.92 to 7.04) |
| F3 skewness | 0.271 | -0.130 (-0.331 to 0.216) | -0.121 (-0.419 to 0.088) |
| F4 excess kurtosis, 1 s | 15.6 | 2.50 (2.10 to 2.81) | 0.311 (0.288 to 0.329) |
| F4 excess kurtosis, 2 s | 8.30 | 1.46 (1.18 to 1.70) | 0.152 (0.136 to 0.182) |
| F4 excess kurtosis, 5 s | 3.43 | 0.578 (0.473 to 0.734) | 0.028 (-0.0035 to 0.080) |
| F4 excess kurtosis, 10 s | 1.66 | 0.203 (0.042 to 0.324) | 0.069 (-0.0027 to 0.140) |
| F4 excess kurtosis, 20 s | 1.13 | 0.119 (0.080 to 0.182) | -0.100 (-0.152 to -0.058) |
| F4 excess kurtosis, 50 s | 0.905 | 0.173 (0.105 to 0.295) | 0.099 (-0.241 to 0.388) |
| F5 Fano factor, 1 s | 33.3 | 30.1 (28.1 to 31.2) | 1.40 (1.28 to 1.55) |
| F5 Fano factor, 2 s | 41.3 | 34.7 (31.8 to 36.4) | 1.45 (1.30 to 1.64) |
| F5 Fano factor, 5 s | 56.3 | 42.0 (37.4 to 44.5) | 1.51 (1.37 to 1.71) |
| F5 Fano factor, 10 s | 74.4 | 47.6 (41.1 to 51.9) | 1.55 (1.39 to 1.78) |
| F5 Fano factor, 20 s | 102.1 | 53.0 (45.2 to 58.3) | 1.57 (1.41 to 1.81) |
| F5 Fano factor, 50 s | 165.2 | 60.2 (51.0 to 67.8) | 1.59 (1.42 to 1.92) |
| F6 ACF of abs r, lag 1 | 0.119 | 0.031 (0.025 to 0.037) | -0.0013 (-0.0057 to 0.0042) |
| F6 mean ACF of abs r, lags 1 to 10 | 0.041 | 0.0076 (0.0054 to 0.011) | -0.0012 (-0.0029 to 0.0003) |
| F7 excess kurtosis of rescaled r | 20.0 | 2.72 (2.28 to 3.08) | 0.422 (0.396 to 0.442) |
| F8 decay exponent of ACF of abs r | 0.458 | not defined | not defined |
| F9 leverage, lag 1 | 0.0094 | -0.0055 (-0.020 to 0.0071) | 0.0028 (-0.0001 to 0.0081) |
| F9 mean leverage, lags 1 to 10 | 0.0039 | -0.0017 (-0.0039 to 0.0016) | 0.0005 (-0.0012 to 0.0024) |
| F10 corr(activity, abs r) | 0.560 | 0.462 (0.451 to 0.472) | 0.172 (0.152 to 0.192) |
| F11 time-scale asymmetry | 0.0038 | 0.0035 (-0.0035 to 0.0092) | -0.0018 (-0.0037 to -0.0005) |

### 6.4 Distance from the real values, and diagnostics of the rollouts

A relative error is $\lvert \text{model} - \text{real} \rvert / \lvert \text{real} \rvert$, computed per rollout and then averaged as in section 6.1.

| quantity | model | BTC | ETH | SOL |
|---|---|---|---|---|
| relative error of the rate (F0) | mimic3 | 0.147 (0.104 to 0.189) | 0.157 (0.127 to 0.187) | 0.049 (0.036 to 0.057) |
|  | mimic4 | 0.143 (0.093 to 0.185) | 0.132 (0.114 to 0.162) | 0.073 (0.055 to 0.101) |
| relative error of the Fano factor, mean over the six windows | mimic3 | 0.632 (0.346 to 0.776) | 0.434 (0.301 to 0.567) | 0.331 (0.289 to 0.403) |
|  | mimic4 | 0.983 (0.978 to 0.986) | 0.987 (0.986 to 0.987) | 0.975 (0.972 to 0.977) |
| relative error of F6, lags 1 to 10 | mimic3 | 0.730 (0.585 to 0.910) | 0.750 (0.620 to 0.879) | 0.817 (0.727 to 0.869) |
|  | mimic4 | 0.983 (0.974 to 0.990) | 1.01 (0.989 to 1.02) | 1.03 (0.993 to 1.07) |
| relative error of F1, lags 1 to 10 | mimic3 | 0.863 (0.763 to 0.914) | 0.941 (0.938 to 0.944) | 0.931 (0.926 to 0.938) |
|  | mimic4 | 0.858 (0.837 to 0.872) | 0.914 (0.902 to 0.926) | 0.917 (0.896 to 0.932) |
| calibrated kappa | mimic3 | 1.22 (1.22 to 1.23) | 1.34 (1.05 to 1.63) | 1.16 (1.13 to 1.18) |
|  | mimic4 | 1.25 (1.12 to 1.32) | 1.00 (0.894 to 1.12) | 1.11 (0.946 to 1.40) |
| simulated rate over the validation-day target | mimic3 | 1.00 (0.963 to 1.04) | 1.01 (0.983 to 1.04) | 1.01 (1.00 to 1.02) |
|  | mimic4 | 0.997 (0.954 to 1.03) | 0.988 (0.972 to 1.01) | 0.985 (0.955 to 1.00) |
| arrivals stored per arrival (branching ratio) | mimic3 | 0.811 (0.794 to 0.834) | 0.862 (0.826 to 0.898) | 0.896 (0.887 to 0.902) |
|  | mimic4 | 0.293 (0.235 to 0.406) | 0.370 (0.247 to 0.441) | 0.408 (0.289 to 0.488) |
| largest total rate reached (per s) | mimic3 | 41,958 (39,068 to 44,125) | 30,131 (24,850 to 35,412) | 228,014 (122,291 to 300,171) |
|  | mimic4 | 716.8 (357.1 to 1,101) | 111.2 (94.2 to 136.6) | 148.1 (56.0 to 326.4) |
| arrivals in the first half over the second half | mimic3 | 1.01 (1.00 to 1.02) | 0.815 (0.651 to 0.978) | 1.01 (0.991 to 1.02) |
|  | mimic4 | 1.00 (1.00 to 1.00) | 1.00 (0.999 to 1.00) | 0.999 (0.998 to 1.00) |

| Fano factor, model over real | model | BTC | ETH | SOL |
|---|---|---|---|---|
| window of 1 s | mimic3 | 0.394 (0.258 to 0.649) | 0.681 (0.625 to 0.736) | 0.904 (0.844 to 0.938) |
|  | mimic4 | 0.030 (0.025 to 0.036) | 0.027 (0.026 to 0.028) | 0.042 (0.038 to 0.047) |
| window of 50 s | mimic3 | 0.287 (0.139 to 0.561) | 0.965 (0.255 to 1.68) | 0.365 (0.309 to 0.410) |
|  | mimic4 | 0.0073 (0.0059 to 0.0097) | 0.0040 (0.0036 to 0.0046) | 0.0096 (0.0086 to 0.012) |

The error of the rate is mostly the difference between two days. The rollouts are calibrated to the rate of the validation day (73.5, 64.2 and 35.3 per second) and compared with the test day (64.2, 56.0 and 37.5 per second), and both models meet their target within 5%. The arrivals stored per arrival are the mean change of the stored arrivals at an arrival in the model's own samples (section 4.3). The largest total rate is the highest value of $\lambda$ just after an arrival in the rollouts.

### 6.5 What the comparison shows

- **Prediction.** mimic3 is ahead by 0.99 to 1.41 nats per arrival. The timing accounts for 80% of the difference on BTC and SOL and for all of it on ETH (section 6.2).
- **Clustering.** mimic3 is closer to the real value in 18, 18 and 19 of the 24 rows of the BTC, ETH and SOL tables in which both models are defined. On each coin the ranges of the two models over their checkpoints do not overlap in 15 of these rows. Thirteen of them are the same on all three coins: the six windows of the Fano factor, the excess kurtosis at 1, 2 and 5 s, both rows of F6, F7 and F10. The rollouts of mimic4 are close to a Poisson process. Their Fano factor is 1.3 to 2.3 at every window, against 33 to 403 in the data, which is 3 to 4% of the real value at 1 s and under 1% at 50 s. mimic3 reaches 39, 68 and 90% of the real value at 1 s and 29, 97 and 37% at 50 s.
- **Tails and volatility.** The excess kurtosis of $r$ at 1 s is 64.4, 9.85 and 15.6 in the data, 1.5 to 2.5 in mimic3 and 0.2 to 0.3 in mimic4. The Hill index of mimic4 (5.3 to 6.2) is close to the 6.0 of Gaussian data, and its autocorrelation of $\lvert r \rvert$ is at zero (lag 1: 0.0075, 0.0053, $-0.0013$ against 0.249, 0.291, 0.119 in the data and 0.068, 0.057, 0.031 in mimic3).
- **Where mimic4 is closer.** mimic4 is closer in 6, 6 and 5 rows. On every coin these include the two rows of F1 (lag 1: 0.053, 0.041, 0.023 against 0.263, 0.322, 0.160 in the data and 0.037, 0.0039, 0.0050 in mimic3), the skewness and the leverage at lag 1. The others are the rate on BTC and ETH, where the two models differ by at most 1.4 arrivals per second, the kurtosis at 50 s on BTC, and the mean leverage on ETH and SOL. In the rows of F1, F3 and F9 both models are far from the real value. The ranges are apart only on ETH, where mimic3 has two checkpoints.
- **What neither model reproduces.** The autocorrelation of the return proxy (F1), its skewness (F3), the leverage (F9) and the size of the tails (F4, F7). The decay exponent F8 is defined in no rollout of mimic4 and in 7 of 24 rollouts of mimic3.

The diagnostics connect these results to section 4. The largest total rate a rollout of mimic4 reached is 56 to 1,101 per second, and in mimic3 it is 24,850 to 300,171 per second. For the fitted mimic4 models the sum of the upper ends of the bands (Proposition 3c) is 359 to 1,787 per second on BTC, 111 to 183 on ETH and 72 to 342 on SOL, at test-day rates of 62.2, 54.7 and 37.5 per second and at $\kappa = 1$: in five of the nine checkpoints the total rate cannot exceed 3.4 times the mean rate of the day. At the end of training 20, 20 and 20 of the 68 emitters sat at the 100 s bound of the memory on BTC, 11, 13 and 11 on ETH and 22, 20 and 19 on SOL, and at most 6 emitters of a checkpoint had a memory under 0.1 s. An arrival of mimic4 stores 0.29 to 0.41 later arrivals and one of mimic3 0.81 to 0.90. As a rough guide, a linear self-exciting process with branching ratio $n$ has the Fano factor $1/(1-n)^2$ at long windows, which is 2.0 to 2.9 for the first range and 28 to 92 for the second. Neither model is linear, but the measured values at 50 s (1.6 to 2.3 and 60 to 389) have these orders.

Four qualifications apply to the comparison.

- It compares the two models as this run trained them. The validation loss of mimic4 was still falling at epoch 12 in all nine tasks (section 7.4 of `mimic3_mimic4_models.md`).
- The memories of mimic4 started at each type's own inter-arrival time (0.20 s to 100 s on BTC), which was my choice. In a three-epoch test on SOL seed 1 the validation loss per window after epoch 1 was 947 with that start and 323 with every memory started at 0.01 s (same section of that note). Part of the difference in the tables therefore belongs to the start. No full run with another start exists.
- The rollouts of mimic3 on ETH rest on seeds 1 and 3, and those of seed 1 are not stationary: the first half of its sequences holds 0.65 times the arrivals of the second half. Its Fano factor of 676 at 50 s contains that trend and raises the ETH mean of mimic3 at the long windows.
- A range is over three checkpoints, or two. It shows the spread between training seeds and is no test of significance.

### 6.6 Sources

The tables are printed by `python3 physics_spec/mimic3_mimic4_results_tables.py` from the files in `physics_spec/mimic3_mimic4_results/`:

- `ALL_REPORTS_mimic4_7d.txt`, the report `experiments/mimic4_7d/ALL_REPORTS.txt` of the cluster (written 2026-12-05 10:27 GMT), which holds the prediction rows and the test-day diagnostics of both models;
- `mimic3_7d/` and `mimic4_7d/`, the result file `stylized_facts_*.json` of every rollout (51 used, and one diagnostic rollout of mimic3 ETH seed 2 that is left out);
- `channel_lines_mimic4_7d.txt`, the diagnostics lines of the mimic4 training logs, which hold the memory of every emitter.

The files were copied from the cluster on 2026-12-07. The cluster could not be reached on 2026-12-09, so they were not compared with it again.

## 7. What the propositions do not cover

- They concern the models as defined. The numerical floors of the code are left out: $10^{-12}$ inside every type rate, and $\lvert 1 + r \rvert \ge 10^{-6}$ in the click of mimic3.
- The backbone enters only through the kick sizes $b(t_i)$, which are taken as given.
- The first-order matrices of Proposition 5 hold near the empty state. Away from it the exact statements of Propositions 4 and 5 apply, and in fitted mimic3 models the click is far from small (section 4.4).
- The propositions do not say which model fits or simulates the data better. Section 6 reports that for one run, with the qualifications of section 6.5.
- The numbers of sections 4 and 8 that describe starting values were computed for this note from the configurations of the BTC runs. The fitted gains (section 4.3), the click statistics (section 4.4) and every number of section 6 come from the copies of the cluster's result files (section 6.6).

## 8. Numerical checks of the propositions

`python3 physics_spec/mimic3_mimic4_table_checks.py` builds both models from the configurations of the cluster tasks `btc/mimic3-s1` and `btc/mimic4-s1` (`mimic3_btc_s1_config.json`, `mimic4_btc_s1_config.json`, next to the script), calls the decoders' own functions, and writes `mimic3_mimic4_table_checks.json`. It runs on the CPU in double precision in a few seconds. Each check was run on the starting values and on a second version in which the learned quantities were moved away from their starting values ($A$ of mimic3 random, $\beta$ and $\tau_e$ perturbed, $s = 450$). The table gives the larger deviation of the two.

| statement | check | result |
|---|---|---|
| (S) | $\max_j \lvert \sum_e \beta_e \ell_{ej} \rvert$; $\sum_e \lambda_e$ against (M4) | $9 \times 10^{-15}$; $6 \times 10^{-16}$ relative |
| Prop. 1(a) | Jacobian at $\psi = 0$ against $2 s\, \mathrm{diag}(\beta) Q\, \mathrm{diag}(\sqrt\gamma)$; its rank at 0 and at a random field | equal; 18 and 18 |
| Prop. 1(b) | off-diagonal entries of $\partial\lambda/\partial\theta$; its rank | exactly 0; 68 |
| Prop. 2(a) | largest rise of $\lambda$ between grid points, 400 random fields, 700 lags from $10^{-8}$ to $10^{3}$ s | 0 (the rate of a single type rose somewhere for 20% of the pairs of field and type) |
| Prop. 2(b) | closed form of $\xi_e(u)$ against the decoder's flow | $5 \times 10^{-12}$ |
| Prop. 2(b) | total rate along a gap, 400 random states | not monotone in all 400; with every $\xi_e = -0.5$ it rises from 11.4 to 45.66 per second (starting values) |
| Lemma 2 | eigenvalues of $D_e^\top D_e$ on $\mathbb{R}^{19}$ against $\mu_\pm$ and $\beta_e^2$ | $2 \times 10^{-15}$ relative |
| Prop. 3(a) | two copies by Kronecker products: pooled rates before and after a click; change of rate in mimic3 over the exact change | $1 \times 10^{-15}$ and $3 \times 10^{-15}$ relative; 2.000 |
| Prop. 3(b) | 20,000 random fields inside the type bands | all inside |
| Prop. 3(c) | band against a search over 200,001 angles; $\lambda_e^+ \lambda_e^- = \beta_e^4$; arrivals per memory time against $1 + \sqrt{1 + q_e^2}$ | $5 \times 10^{-8}$; $2 \times 10^{-14}$; $4 \times 10^{-16}$ relative |
| Prop. 4(a) | click factor across the 18 modes; against $1/(1+r)$; types whose rate changed, for each of the 68 arriving types | spread $2 \times 10^{-13}$; $7 \times 10^{-15}$; 68 of 68 |
| Prop. 4(b) | tables set to zero: change of the other 67 ratios; of the other 67 rates; own ratio against the formula | $2 \times 10^{-16}$; $9 \times 10^{-16}$ relative; $2 \times 10^{-14}$ |
| Prop. 4 | state after an arrival against click plus feedback, both models | $1 \times 10^{-14}$; $2 \times 10^{-14}$ |
| Prop. 5(a) | $H^{(3)}(u)$ against the decoder at lags 0, 1 ms, 1 s (tables scaled by $10^{-9}$) | within $4 \times 10^{-6}$ relative |
| Prop. 5(a) | rank of $H^{(3)}$ at lags 0, 1 ms, 1 s; column sums over the largest entry | 18, 14, 8; $2 \times 10^{-15}$ |
| Prop. 5(b) | $H^{(4)}(u)$ against the decoder at the same lags | within $1.2 \times 10^{-6}$ relative |
| Prop. 5(b) | rank of $H^{(4)}$ at the three lags; column sums over the largest entry | 67, 67, 67; 1.1 to 2.9 |
| Prop. 6(a) | 600 arrivals, $\kappa = 1.7$: field with gain $s$ against gain $\kappa s$; rates and compensators | identical; $4 \times 10^{-16}$ relative |
| Prop. 6(b) | 600 arrivals, $\kappa = 1.7$: states, rates, compensators against factor 1 at gaps $\kappa\Delta_i$; log-likelihood difference minus $N \log\kappa$ | $2 \times 10^{-11}$; $4 \times 10^{-10}$; $5 \times 10^{-15}$; $4 \times 10^{-10}$ |
| Prop. 6(b)3 | the model with $\tau_e/\kappa$, $\sqrt\kappa\beta_e$ at factor 1 | rates within $2 \times 10^{-10}$ relative |

Two results depend on the variant. The ranks 18, 14, 8 of $H^{(3)}$ are those of the second version. At the starting values they are 10, 8, 5, because $A$ starts with nine equal columns and so has rank 1. The numerical rank counts singular values above $10^{-9}$ of the largest, and it falls with the lag because the modes with $\tau_j \ll u$ have decayed below that threshold. In the check of Proposition 6(a) the fields of mimic3 at gaps $\kappa\Delta_i$ differ from those at gaps $\Delta_i$ by their own size or more, as expected for a model whose memories do not change with $\kappa$.
