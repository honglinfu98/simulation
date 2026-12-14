"""mimic6 -- colour = type: one light of K colours, a prism, K detectors.

The user's arrangement of 2026-12-14.  A photon carries its type as its
colour, so the type of an arrival is decided at the source.  The sorter is a
fixed prism: detector c sees the light of colour c and nothing else.  There is
one emitter (one shared light, with a gain s as in mimic3), and an arrival of
type a pumps every colour c through a learned table J[c, a].  Every equation is
that of homodyne counting with one detector per output (Wiseman and Milburn
1993) for ONE emitter:

    emitter    a ground level and K manifolds, one per colour.  Manifold c has M levels.  It
               radiates into one output, of colour c, and its levels are coupled to each other
               by a Hamiltonian (a radiating level with M - 1 storage levels behind it).
               Its M eigenmodes decay at omega_m = 1 / tau_m, the memories given (the nine of
               mimic3 by default), the same for every colour.  One output drains all M modes,
               so the modes of a colour are not orthogonal: their overlaps are
                   S_mn = 2 sqrt(omega_m omega_n) / (omega_m + omega_n)       (S_mm = 1),
               fixed by the memories.  gamma_m = 2 omega_m.
    state      psi [K, M]: amplitude of colour c in memory m, relative to a ground amplitude 1
    learned    gain s; reference amplitudes beta_c > 0; tables a, c [K, K, M]; kick layer
               V [K M, H]; the backbone

    C1  light at detector c   A_c = sum_m sqrt(gamma_m) psi_cm          (colour c only: the prism)
        energy                E = sum_c psi_c^T S psi_c
    C2  type rates            rate_c = s [ (A_c + beta_c g)^2 + beta_c^2 E ] / (g^2 + E)
                              (g: ground amplitude; g = 1 in every stored state)
    C3  total rate            lambda = s [ B + (sum_c A_c^2 + 2 g sum_c beta_c A_c) / (g^2 + E) ],
                              B = sum_c beta_c^2;   marks p(c | t) = rate_c / lambda
    C4  between arrivals      psi_cm(u) = psi_cm exp(-omega_m u)
                              g(u) = 1 - sum_c beta_c sum_m (2 / sqrt(gamma_m)) (1 - exp(-omega_m u)) psi_cm
    C5  compensator           s [ B u - log( (g(u)^2 + E(u)) / (1 + E(0)) ) ]
    C6  arrival of type e     g <- g + A_e / beta_e  (the click of detector e; psi stays), then
                              the state is scaled back to g = 1: every colour is divided by
                              the same number
    C7  feedback              psi_cm <- psi_cm + k_cm,   k = G(t_i) (1_e - p_i),
                              G = a + b(t_i) * c:  k_cm = (a[e, c, m] - sum_e' p_e' a[e', c, m])
                                                          + b_cm(t_i) (c[e, c, m] - sum_e' p_e' c[e', c, m])
                              p_i = p(. | t_i-) (detached), b(t_i) = unit * V g(t_i-) from the backbone
    C8  stored arrivals       N = s log( (1 + E) / g_inf^2 ),  g_inf = 1 - sum_c beta_c sum_m (2 / sqrt(gamma_m)) psi_cm:
                              the arrivals above the reference rate s B that the state would
                              still release if nothing else happened

C1, C2, C4, C5 and C6 are the click rate, the evolution without a click and the
state after a click for the detector operators L_c + beta_c, L_c = |0><l_c|,
with the Hamiltonian term -i beta_c (L_c - L_c^T) / 2 that a reference brings.
In an orthonormal basis of manifold c the generator is A = S^(1/2) diag(-omega)
S^(-1/2) = -l l^T / 2 + (coherent couplings), l = S^(-1/2) sqrt(gamma); the
coordinates psi are those of its eigenmodes, each scaled so that psi_cm^2 is
the energy the mode would hold alone.  C5 is minus the log of the norm C4
leaves, so the likelihood needs no numerical integral.

What the prism fixes.  The K outputs read K independent directions, so the
balanced arrangement of mimic3 (sum_e beta_e l_e = 0) has only beta = 0 as a
solution: each colour has its own reference, and the references move the
ground amplitude between arrivals (second line of C4).  The total rate can
therefore rise inside a gap; the sampler bounds it over a window ahead
(thinning_window).  Light of different colours never meets at a detector.
The colours share the ground amplitude: the norm g^2 + E, the click C6 (it
rescales all colours), and the drift of g in C4 (a signed sum over all
colours).  At detector c the M memory components of colour c add in amplitude
before the square, each of them a signed sum of the kicks of all earlier
arrivals, of every type.

The gain s is kept as in mimic3 (many emitters observed together): the rates
and the compensator are those of s emitters in the same state, and the state
one emitter has after a click or a quiet interval is given to all of them.
kappa (the calibrated factor of the rollouts) multiplies the rates, i.e. the
gain, as in mimic3.

Computation.  The kick of arrival i needs p at its left limit, and C6 needs
the light at the detector that clicked: a sequential pass without gradients.
With gradients the states are rebuilt in parallel with p, the divisor of C4
and the factor of C6 fixed: the recursion is then linear and diagonal in the
modes (a doubling scan), as in mimic3.  Each gap keeps the gradient of its
own g(u) (in C5 and in the rates at its end); what is held fixed is the way
that divisor and the click factor reach later arrivals.

State layout (K M extra columns after the backbone's, colour by colour):
    right (packed) : [backbone packed ((2L-1) H) | psi (K M)]
    left / query   : [u (H)                      | psi (K M)]
old_states forms accepted:  [B, L, H] (the field cold-starts at zero),
    [B, L*H + K M] (TBPTT / stateful-validation carry), [B, (2L-1)*H + K M].
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2p2_decoder import SS2P2SetDecoder

DEFAULT_MEMORIES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)   # seconds: the memories of mimic3
RATE_FLOOR = 1e-12
REF_UNIT = 1.0             # log beta_c = log beta0_c + REF_UNIT * ref_raw_c
GAUGE_FLOOR = 1e-6         # floor of |g(u)| when a state is scaled back to g = 1 (C4)
CLICK_FLOOR = 1e-6         # floor of |1 + A_e / beta_e| in the state after a click (C6): |f| <= 1e6
STORED_FLOOR = 1e-6        # floor of |g_inf| / sqrt(1 + E) in the stored arrivals C8 (diagnostics only)
GATED_VAR = 0.114          # E[g_h^2] of the gated backbone output that feeds the kick layer


def overlap_matrix(memories: Sequence[float]) -> torch.Tensor:
    """S [M, M] (float64): S_mn = 2 sqrt(omega_m omega_n) / (omega_m + omega_n).
    The overlaps of the M decaying modes of one colour when one output drains
    them all; positive definite for distinct memories."""
    om = torch.tensor([1.0 / float(t) for t in memories], dtype=torch.float64)
    return 2.0 * torch.sqrt(om.unsqueeze(0) * om.unsqueeze(1)) / (om.unsqueeze(0) + om.unsqueeze(1))


def mimic6_init_scales(type_rates: Optional[Sequence[float]], rate: float, n_types: int,
                       memories: Sequence[float] = DEFAULT_MEMORIES, branch_table: float = 0.1,
                       branch_network: float = 0.3, fill: float = 0.1, hidden: int = 64,
                       rate_floor_share: float = 1e-5) -> Dict[str, object]:
    """Starting gain, reference rates and kick units.

    type_rates: arrivals per second of every scored type on the training
    split (None: the data rate split evenly).  A type that is absent there is
    given the share `rate_floor_share` of the data rate.

    Kicks.  A kick k on the empty field adds s k^T S k stored arrivals; for
    kicks of independent sign in the M memories that is s sum_m k_m^2 on
    average (S_mm = 1).  The table starts with `branch_table` stored arrivals
    per arrival and the network with `branch_network`, split evenly over the
    memories, and over the colours in proportion to the share of each type
    (colour c emits type c only).  Units per colour.

    Gain: as in mimic3, the arrivals stored in the field at those sizes,
    rate * (branch_table + branch_network) * mean memory / 2, are the
    fraction `fill` of s.  Reference: s beta_c^2 = (1 - branch_table -
    branch_network) of the type's rate (at least 5%).
    """
    m = max(float(rate), 1e-6)
    mem = [float(t) for t in memories]
    M = len(mem)
    r = [m / n_types] * n_types if type_rates is None else [max(float(x), 0.0) for x in type_rates]
    if len(r) != n_types:
        raise ValueError(f"type_rates has {len(r)} entries, vocabulary has {n_types}")
    floor = m * float(rate_floor_share)
    r = [max(x, floor) for x in r]
    total = sum(r)
    share = [x / total for x in r]
    nu = float(branch_table) + float(branch_network)
    stored = m * nu * (sum(mem) / M) / 2.0
    s = max(stored / max(float(fill), 1e-6), 1.0)
    ref_share = max(1.0 - nu, 0.05)
    kick_var = GATED_VAR * 2.0 * hidden / (hidden + n_types * M)     # E[(V g)_j^2] of a fresh kick layer (xavier V)
    return {"gain": s, "memories": mem, "reference_share": ref_share,
            "reference_rates": [ref_share * x for x in r],
            "alpha": [math.sqrt(float(branch_table) * sh / (s * M)) for sh in share],
            "kick_unit": [math.sqrt(float(branch_network) * sh / (s * M * kick_var)) for sh in share],
            "branching_start": nu}


class Mimic6Decoder(SS2P2SetDecoder):
    is_mimic6 = True
    consistent_query_path = True      # the backbone's query path is its event path
    takes_gaps = True                 # get_states_and_event_left_states(..., gaps=)
    closed_compensator = True         # closed_gap_compensators replaces the quadrature

    def __init__(
        self,
        channel_embedding: nn.Embedding,
        time_embedding: Optional[nn.Module] = None,
        recurrent_hidden_size: int = 128,
        num_channels: Optional[int] = None,
        num_layers: int = 2,
        dropout: float = 0.0,
        input_dependent_dynamics: bool = True,
        target_rate: float = 40.6,
        use_scan: bool = False,
        type_rates: Optional[Sequence[float]] = None,
        memories: Sequence[float] = DEFAULT_MEMORIES,
        branch_table: float = 0.1,
        branch_network: float = 0.3,
        fill: float = 0.1,
        time_quantum: float = 1e-6,
        click: bool = True,
        **_ignore,
    ):
        super().__init__(
            channel_embedding=channel_embedding,
            time_embedding=time_embedding,
            recurrent_hidden_size=recurrent_hidden_size,
            num_channels=num_channels,
            num_layers=num_layers,
            dropout=dropout,
            input_dependent_dynamics=input_dependent_dynamics,
            target_rate=target_rate,
            wnorm_cap=0.0,
            use_scan=use_scan,
        )
        # SS2P2's rate head and mark head are replaced by the detectors.
        del self.rate_w, self.raw_scale, self.mark
        K = self.K
        mem = [float(t) for t in memories]
        if not mem or min(mem) <= 0:
            raise ValueError("memories must be positive")
        if len(set(mem)) != len(mem):
            raise ValueError("the memories of a colour must be distinct (equal memories are one mode)")
        self.M = len(mem)
        self.n = K * self.M                # field columns of the packed state
        self.carry_extra_dim = self.n
        self.time_quantum = float(time_quantum or 0.0)
        self.click = bool(click)           # C6; False leaves the field in place at an arrival (comparisons)
        sc = mimic6_init_scales(type_rates, target_rate, K, mem, branch_table, branch_network, fill,
                                hidden=self.recurrent_hidden_size)
        self.init_scales = dict(sc)
        self.register_buffer("omega", torch.tensor([1.0 / t for t in mem], dtype=torch.float64))
        self.register_buffer("overlap", overlap_matrix(mem))
        self.register_buffer("log_ref0", torch.tensor([0.5 * math.log(r / sc["gain"]) for r in sc["reference_rates"]],
                                                      dtype=torch.float64))
        self.register_buffer("alpha", torch.tensor(sc["alpha"], dtype=torch.float32))          # [K] units of the table a, per colour
        self.register_buffer("kick_unit", torch.tensor(sc["kick_unit"], dtype=torch.float32))  # [K] units of the kick sizes b
        self.log_gain = nn.Parameter(torch.tensor(math.log(sc["gain"])))
        self.ref_raw = nn.Parameter(torch.zeros(K))
        # a [K, K, M]: [type that arrived, colour that is pumped, memory]  (C7)
        self.amp_raw = nn.Parameter(torch.randn(K, K, self.M))
        # c [K, K, M]: the same, multiplied by the kick size the backbone sets for that colour and memory
        self.bg_table = nn.Parameter(torch.randn(K, K, self.M))
        self.kick = nn.Linear(self.recurrent_hidden_size, self.n)
        nn.init.xavier_uniform_(self.kick.weight)
        nn.init.zeros_(self.kick.bias)
        self.collect_stats = False
        self._stats: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- parameters
    @staticmethod
    def _wide(device) -> torch.dtype:
        return torch.float32 if device.type == "mps" else torch.float64

    def gain(self) -> torch.Tensor:
        return torch.exp(self.log_gain)

    def reference_amplitudes(self) -> torch.Tensor:
        """beta_c > 0, [K] (wide).  The rates do not change when beta_c and the
        light of colour c change sign together, so the sign is fixed."""
        w = self._wide(self.ref_raw.device)
        return torch.exp(self.log_ref0.to(w) + REF_UNIT * self.ref_raw.to(w))

    def dark(self) -> torch.Tensor:
        """beta_c^2, [K]: the rate of type c over the gain when the field is empty."""
        b = self.reference_amplitudes()
        return b * b

    def amplitudes(self) -> torch.Tensor:
        """a, [K, K M]: row e is what an arrival of type e adds to psi (colour c in units of alpha_c)."""
        return (self.amp_raw * self.alpha.to(self.amp_raw.dtype).view(1, -1, 1)).reshape(self.K, self.n)

    def network_table(self) -> torch.Tensor:
        """c, [K, K M]: row e multiplies the kick sizes the backbone sets."""
        return self.bg_table.reshape(self.K, self.n)

    def _consts(self, dtype=None, device=None) -> SimpleNamespace:
        """om = omega [M], sg = sqrt(gamma) [M], q = 2 / sqrt(gamma) [M], S [M, M],
        b = beta [K], B = sum beta^2, in wide precision."""
        device = device or self.ref_raw.device
        w = dtype or self._wide(device)
        om = self.omega.to(device=device, dtype=w)
        sg = torch.sqrt(2.0 * om)
        b = self.reference_amplitudes().to(device=device, dtype=w)
        return SimpleNamespace(om=om, sg=sg, q=2.0 / sg, S=self.overlap.to(device=device, dtype=w),
                               b=b, B=(b * b).sum())

    def snap_gaps(self, gaps: torch.Tensor) -> torch.Tensor:
        """Observed gaps rounded to the feed's clock tick (no-op when time_quantum = 0)."""
        if self.time_quantum <= 0:
            return gaps
        return torch.round(gaps / self.time_quantum) * self.time_quantum

    # ------------------------------------------------------------- one emitter
    def _shape(self, field: torch.Tensor) -> torch.Tensor:
        """[..., K M] -> [..., K, M] in wide precision."""
        return field.to(self._wide(field.device)).reshape(*field.shape[:-1], self.K, self.M)

    @staticmethod
    def _energy(psi: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """E = sum_c psi_c^T S psi_c for psi [..., K, M] -> [...]."""
        return ((psi @ C.S) * psi).sum(dim=(-1, -2))

    @staticmethod
    def _rates_g(g: torch.Tensor, psi: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """C2 over the gain for a state (g [...], psi [..., K, M]) of any norm -> [..., K]."""
        amp = psi @ C.sg + C.b * g.unsqueeze(-1)
        energy = Mimic6Decoder._energy(psi, C).unsqueeze(-1)
        return (amp * amp + C.b * C.b * energy) / ((g * g).unsqueeze(-1) + energy) + RATE_FLOOR

    @staticmethod
    def _flow(psi: torch.Tensor, dt: torch.Tensor, C: SimpleNamespace):
        """C4: the state (g [...], psi [..., K, M]) at elapsed time dt [...] after (1, psi)."""
        e = dt.clamp(min=0.0).unsqueeze(-1) * C.om                       # [..., M]
        lost = -torch.expm1(-e)
        drift = ((psi * (lost * C.q).unsqueeze(-2)).sum(dim=-1) * C.b).sum(dim=-1)
        return 1.0 - drift, psi * torch.exp(-e).unsqueeze(-2)

    @staticmethod
    def _floored(x: torch.Tensor, floor: float) -> torch.Tensor:
        return torch.where(x.abs() < floor, torch.where(x < 0, torch.full_like(x, -floor), torch.full_like(x, floor)), x)

    @staticmethod
    def _click_factor(amp_own: torch.Tensor, ref_own: torch.Tensor) -> torch.Tensor:
        """f = beta_e / (beta_e + A_e) (C6 in the scale g = 1), |beta_e + A_e| floored at CLICK_FLOOR beta_e."""
        den = ref_own + amp_own
        lim = CLICK_FLOOR * ref_own.abs() + torch.finfo(den.dtype).tiny
        den = torch.where(den.abs() < lim, torch.where(den < 0, -lim, lim), den)
        return ref_own / den

    @staticmethod
    def _stored(g: torch.Tensor, psi: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """C8 over the gain for a state (g, psi) of any norm -> [...]."""
        n2 = g * g + Mimic6Decoder._energy(psi, C)
        g_inf = g - ((psi * C.q).sum(dim=-1) * C.b).sum(dim=-1)
        return torch.log(n2 / torch.maximum(g_inf * g_inf, (STORED_FLOOR ** 2) * n2))

    def stored_arrivals(self, field: torch.Tensor) -> torch.Tensor:
        """C8 over the gain for stored states [..., K M] -> [...] (wide)."""
        psi = self._shape(field)
        return self._stored(torch.ones(psi.shape[:-2], device=psi.device, dtype=psi.dtype), psi,
                            self._consts(psi.dtype, psi.device))

    # ------------------------------------------------------------- heads
    def _split(self, h: torch.Tensor):
        H = self.recurrent_hidden_size
        if h.shape[-1] != H + self.n:
            raise ValueError(f"head input has width {h.shape[-1]}, expected {H + self.n} ([u | psi]); "
                             f"was the state built by another decoder?")
        return h[..., :H], h[..., H:]

    def field_type_rates(self, field: torch.Tensor) -> torch.Tensor:
        """rate_c / s for stored states [..., K M] -> [..., K]  (C2).  Wide
        precision whatever the input, returned in the input's dtype."""
        psi = self._shape(field)
        C = self._consts(psi.dtype, psi.device)
        g = torch.ones(psi.shape[:-2], device=psi.device, dtype=psi.dtype)
        return self._rates_g(g, psi, C).to(field.dtype)

    def field_rate(self, field: torch.Tensor) -> torch.Tensor:
        """lambda for stored states [..., K M] -> [...]  (C3)."""
        psi = self._shape(field)
        C = self._consts(psi.dtype, psi.device)
        g = torch.ones(psi.shape[:-2], device=psi.device, dtype=psi.dtype)
        return (self.gain().to(psi.dtype) * self._rates_g(g, psi, C).sum(dim=-1)).to(field.dtype)

    def ground_intensity(self, h: torch.Tensor) -> torch.Tensor:
        return self.field_rate(self._split(h)[1])

    def mark_score(self, h: torch.Tensor, state_features=None) -> torch.Tensor:
        """log(rate_c / s): softmax of it is p(c | t) = rate_c / lambda (C3)."""
        return torch.log(self.field_type_rates(self._split(h)[1]))

    def rate_bounds(self):
        """(rate of the references alone, a ceiling of lambda): s B and
        s (B + Gamma + sqrt(B Gamma)), Gamma = 2 sum_m omega_m the emission
        rate of a manifold's radiating level.  The first is the rate of the
        empty field; it is not a floor (light that works against a reference
        lowers its type's rate)."""
        s = float(self.gain())
        B = float(self.dark().sum())
        Gam = 2.0 * float(self.omega.sum())
        return s * B, s * (B + Gam + math.sqrt(B * Gam))

    # ------------------------------------------------------------- field dynamics
    def _decay_field(self, field: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """C4 on stored states: [..., K M] after elapsed time dt [...], scaled back to g = 1 (wide)."""
        psi = self._shape(field)
        C = self._consts(psi.dtype, psi.device)
        g, pu = self._flow(psi, dt.to(psi.dtype), C)
        return (pu / self._floored(g, GAUGE_FLOOR).unsqueeze(-1).unsqueeze(-1)).flatten(-2)

    @staticmethod
    def _gap_field(psi: torch.Tensor, u: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """-log( (g(u)^2 + E(u)) / (1 + E(0)) ) for psi [..., K, M] and u [...]
        (broadcast against each other) -> [...].  Uses the M x M Gram of the
        colours, so a state costs K M^2 once and M^2 per elapsed time, and
        expm1, so short gaps do not cancel."""
        W = torch.einsum("...cm,...cn->...mn", psi, psi) * C.S               # [..., M, M]
        v = (psi * C.b.unsqueeze(-1)).sum(dim=-2) * C.q                       # [..., M]: drift of g per memory
        E0 = W.sum(dim=(-1, -2))
        D = (v * (-torch.expm1(-(u.unsqueeze(-1) * C.om)))).sum(dim=-1)
        pair = C.om.unsqueeze(0) + C.om.unsqueeze(1)
        dE = (W * torch.expm1(-(u.unsqueeze(-1).unsqueeze(-1) * pair))).sum(dim=(-1, -2))
        delta = (-2.0 * D + D * D + dE) / (1.0 + E0)
        return -torch.log1p(delta.clamp(min=-1.0 + 1e-300))

    def closed_gap_compensators(self, right_states: torch.Tensor, gaps: torch.Tensor,
                                scale: float = 1.0) -> torch.Tensor:
        """C5: int_0^gap lambda du in closed form.  right_states [..., D] packed
        right states (or just the field, [..., K M]); gaps [...] >= 0.  Returns
        [...].  `scale` multiplies the rates (kappa of the rollouts)."""
        psi = self._shape(right_states[..., -self.n:])
        w = psi.dtype
        C = self._consts(w, psi.device)
        u = gaps.to(w).clamp(min=0.0)
        out = self.gain().to(w) * float(scale) * (C.B * u + self._gap_field(psi, u, C))
        return out.to(gaps.dtype)

    def _kick_sizes(self, u_left: torch.Tensor) -> torch.Tensor:
        """b(t_i) [.., K M]: kick sizes from the backbone output at the left limit of an arrival."""
        g = torch.sigmoid(self.gate(u_left)) * torch.tanh(u_left)
        return self.kick(g) * self.kick_unit.to(u_left.dtype).repeat_interleave(self.M)

    @torch.no_grad()
    def _sequential(self, d, lost, types, typed, sizes, psi0, A, Cb, C, keep: bool):
        """The field over a window, arrival by arrival (no gradients, CPU).

        d, lost [B, N, M]: exp(-omega dt) and 1 - exp(-omega dt) of every gap;
        types, typed [B, N]; sizes [B, N, K M]; psi0 [B, K M].  Per arrival:
        C4 (and the scale g = 1), p from C2 at the left limit, the click C6,
        the kicks C7.  Returns p [B, N, K], the divisors gd [B, N] of C4 and
        the factors f [B, N] of C6, and with keep the left / right states
        [B, N, K M]; all on the CPU.
        """
        B, N, M = d.shape
        K, n = self.K, self.n
        cpu = torch.device("cpu")
        w = d.dtype
        psi = psi0.to(cpu, w).reshape(B, K, M).clone()
        A, Cb = A.to(cpu, w), Cb.to(cpu, w)
        sg, b, S = C.sg.detach().to(cpu, w), C.b.detach().to(cpu, w), C.S.to(cpu, w)
        b2 = b * b
        types = types.to(cpu)
        typed = typed.to(cpu).bool()
        d_s = d.to(cpu).unbind(1)
        lq_s = (lost.to(cpu) * C.q.detach().to(cpu, w)).unbind(1)
        size_s = sizes.to(cpu, w).unbind(1)
        typed_s = typed.to(w).unsqueeze(-1).unbind(1)
        AC = torch.cat([A, Cb], dim=1)                                    # one product for both tables
        ar = torch.arange(B)
        ps, gds, fs, lefts, rights = [], [], [], [], []
        for i in range(N):
            g = 1.0 - (psi * lq_s[i].unsqueeze(1)).sum(dim=-1) @ b       # C4
            g = self._floored(g, GAUGE_FLOOR)
            left = psi * (d_s[i] / g.unsqueeze(-1)).unsqueeze(1)
            amp = left @ sg                                               # C1
            energy = ((left @ S) * left).sum(dim=(1, 2)).unsqueeze(-1)
            ab = amp + b
            rel = (ab * ab + b2 * energy) / (1.0 + energy) + RATE_FLOOR   # C2
            p = rel / rel.sum(dim=-1, keepdim=True)
            e = types[:, i]
            if self.click:
                f = self._click_factor(amp[ar, e], b[e])                  # C6
                f = torch.where(typed[:, i], f, torch.ones_like(f))
            else:
                f = torch.ones_like(g)
            pAC = p @ AC
            k = ((A[e] - pAC[:, :n]) + (Cb[e] - pAC[:, n:]) * size_s[i]) * typed_s[i]      # C7
            psi = left * f.view(B, 1, 1) + k.view(B, K, M)
            ps.append(p); gds.append(g); fs.append(f)
            if keep:
                lefts.append(left.reshape(B, n)); rights.append(psi.reshape(B, n))
        st = lambda parts: torch.stack(parts, dim=1)
        out = {"p": st(ps), "gd": st(gds), "f": st(fs)}
        if keep:
            out["left"], out["right"] = st(lefts), st(rights)
        return out

    @staticmethod
    def _scan(x0: torch.Tensor, hom: torch.Tensor, inh: torch.Tensor) -> torch.Tensor:
        """Inclusive scan of x_i = hom_i x_{i-1} + inh_i (Hillis-Steele doubling).
        x0 [B, K, M]; hom [B, N, 1, M] (the same for every colour); inh
        [B, N, K, M] -> [B, N, K, M]."""
        A, Bv = hom, inh
        n, shift = inh.shape[1], 1
        while shift < n:
            A_prev = F.pad(A[:, :-shift], (0, 0, 0, 0, shift, 0), value=1.0)
            B_prev = F.pad(Bv[:, :-shift], (0, 0, 0, 0, shift, 0), value=0.0)
            Bv = A * B_prev + Bv
            A = A * A_prev
            shift *= 2
        return A * x0.unsqueeze(1) + Bv

    def _field_scan(self, marks, dt, sizes, psi0):
        """Left / right limits of psi over a window.  dt [B, N] (wide), sizes
        [B, N, K M].  Returns right [B, N+1, K M] (index 0 = the carried
        field) and left [B, N, K M], in wide precision."""
        B, N = dt.shape
        K, M, n = self.K, self.M, self.n
        w = dt.dtype
        C = self._consts(w, dt.device)
        e = dt.unsqueeze(-1) * C.om                                                 # [B, N, M]
        d = torch.exp(-e)
        lost = -torch.expm1(-e)
        mf = marks.float()
        typed = mf.sum(dim=-1) > 0                                                  # [B, N]
        types = mf.argmax(dim=-1)                                                   # scored type
        A = self.amplitudes().to(w)
        Cb = self.network_table().to(w)
        sizes = sizes.to(w)
        psi0w = dt.new_zeros(B, n) if psi0 is None else psi0.to(w)
        grad = torch.is_grad_enabled()
        seq = self._sequential(d.detach(), lost.detach(), types, typed, sizes.detach(), psi0w.detach(),
                               A.detach(), Cb.detach(), C, keep=not grad)
        if grad:
            # the same recursion with p, the divisor of C4 and the factor of C6 fixed:
            # left_i = (d_i / gd_i) (f_{i-1} left_{i-1} + k_{i-1}),  right_i = f_i left_i + k_i
            p = seq["p"].to(device=dt.device, dtype=w)
            gd = seq["gd"].to(device=dt.device, dtype=w)
            f = seq["f"].to(device=dt.device, dtype=w)
            tf = typed.to(w).unsqueeze(-1)
            k = (((A[types] - p @ A) + (Cb[types] - p @ Cb) * sizes) * tf).reshape(B, N, K, M)
            f_prev = torch.cat([f.new_ones(B, 1), f[:, :-1]], dim=1)
            k_prev = torch.cat([k.new_zeros(B, 1, K, M), k[:, :-1]], dim=1)
            dg = d / gd.unsqueeze(-1)                                               # [B, N, M]
            left = self._scan(psi0w.reshape(B, K, M), (dg * f_prev.unsqueeze(-1)).unsqueeze(2),
                              dg.unsqueeze(2) * k_prev)                             # [B, N, K, M]
            right = left * f.view(B, N, 1, 1) + k                                   # [B, N, K, M]
            # The left limit handed to the heads keeps the gradient of its own divisor: g(u) of
            # C4 from the right state the gap started from (the same dependence C5 has).  The
            # recursion above carries the divisor as a number.
            prev = torch.cat([psi0w.reshape(B, 1, K, M), right[:, :-1]], dim=1)
            g_live = 1.0 - (prev * (lost * C.q).unsqueeze(2)).sum(dim=-1) @ C.b     # [B, N]
            g_ad = gd + (g_live - g_live.detach())                                  # the value of gd (floored)
            left = (left * (gd / g_ad).view(B, N, 1, 1)).reshape(B, N, n)
            right = right.reshape(B, N, n)
        else:
            left, right = seq["left"].to(dt.device), seq["right"].to(dt.device)
        right = torch.cat([psi0w.unsqueeze(1), right], dim=1)
        if self.collect_stats:
            self._add(self._window_stats(seq, dt.detach(), types, typed, sizes.detach(), psi0w.detach(),
                                         A.detach(), Cb.detach(), C,
                                         left.detach(), right.detach()))
        return right, left

    # ------------------------------------------------------------- the sampler's bound
    @torch.no_grad()
    def window_bound(self, g0: torch.Tensor, psi0: torch.Tensor, h: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """An upper bound of lambda / s over the elapsed times [0, h] after
        the state (g0 [m], psi0 [m, K, M]) of any norm, for window lengths h
        [m, J] -> [m, J].

        Over the window every term of A_c = sum_m sqrt(gamma_m) psi_cm lies
        between its value now and its value at h, and so does every term of
        the drift of g, so A_c and g lie in intervals; E falls from its value
        now to its value at h.  The bound is the largest value of C3 (as the
        sum of squares of C2) over that box.  It tends to the rate itself as
        h -> 0."""
        eh = torch.exp(-(h.unsqueeze(-1) * C.om))                                  # [m, J, M]
        t0 = (psi0 * C.sg).unsqueeze(1)                                            # [m, 1, K, M]
        t1 = t0 * eh.unsqueeze(2)
        a_lo = torch.minimum(t0, t1).sum(dim=-1)                                   # [m, J, K]
        a_hi = torch.maximum(t0, t1).sum(dim=-1)
        v = (psi0 * C.q * C.b.unsqueeze(-1)).unsqueeze(1) * (1.0 - eh).unsqueeze(2)   # [m, J, K, M]
        g_lo = g0.unsqueeze(1) - v.clamp(min=0.0).sum(dim=(-1, -2))                # [m, J]
        g_hi = g0.unsqueeze(1) - v.clamp(max=0.0).sum(dim=(-1, -2))
        lo = a_lo + C.b * g_lo.unsqueeze(-1)
        hi = a_hi + C.b * g_hi.unsqueeze(-1)
        num = torch.maximum(lo * lo, hi * hi).sum(dim=-1) + C.B * self._energy(psi0, C).unsqueeze(1)
        e_lo = self._energy(psi0.unsqueeze(1) * eh.unsqueeze(2), C)                # [m, J]
        cross = (g_lo <= 0) & (g_hi >= 0)
        g2 = torch.where(cross, torch.zeros_like(g_lo), torch.minimum(g_lo * g_lo, g_hi * g_hi))
        return num / (g2 + e_lo).clamp_min(1e-300) + RATE_FLOOR * self.K

    @torch.no_grad()
    def thinning_window(self, psi0: torch.Tensor, t0: torch.Tensor, gk: float, C: SimpleNamespace,
                        eta: float = 2.0, levels: int = 6):
        """For right states psi0 [m, K, M] at elapsed times t0 [m]: a window
        length h [m] and a bound of gk * lambda / s on [t0, t0 + h] ([m]).
        The longest of the windows eta / rate * 4^-j, j < levels, whose bound
        expects at most 2 eta proposals; if none does, the shortest one cut
        to that many proposals."""
        g0, p0 = self._flow(psi0, t0, C)
        lam0 = gk * self._rates_g(g0, p0, C).sum(dim=-1)
        hs = (float(eta) / lam0).unsqueeze(1) * (0.25 ** torch.arange(int(levels), device=psi0.device, dtype=psi0.dtype))
        bd = gk * self.window_bound(g0, p0, hs, C)                                 # [m, levels]
        cap = 2.0 * float(eta)
        ok = bd * hs <= cap
        idx = torch.where(ok.any(dim=1), ok.to(torch.uint8).argmax(dim=1),
                          torch.full_like(ok[:, 0], int(levels) - 1, dtype=torch.long)).unsqueeze(1)
        h, m_b = hs.gather(1, idx).squeeze(1), bd.gather(1, idx).squeeze(1)
        return torch.minimum(h, cap / m_b), m_b

    # ------------------------------------------------------------- state plumbing
    def _unpack_old(self, old_states):
        base_old, psi0 = None, None
        if old_states is not None:
            L, H, n = self.num_layers, self.recurrent_hidden_size, self.n
            if old_states.dim() == 3:
                base_old = old_states
            elif old_states.shape[-1] in (L * H + n, (2 * L - 1) * H + n):
                psi0 = old_states[:, -n:]
                base_old = old_states[:, : L * H].reshape(-1, L, H)
            else:
                raise ValueError(f"mimic6 old_states shape {tuple(old_states.shape)} unrecognized")
        return base_old, psi0

    def get_states_and_event_left_states(self, marks, timestamps, old_states=None, gaps=None):
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        base_old, psi0 = self._unpack_old(old_states)
        right_b, left_b = super().get_states_and_event_left_states(marks, timestamps, old_states=base_old)
        B, N = timestamps.shape
        w = self._wide(timestamps.device)
        if gaps is None:
            t = timestamps.to(w)
            dt = t - torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)
        else:
            dt = gaps.reshape(B, N).to(w)
        dt = dt.clamp(min=0.0)
        # kick sizes from the backbone output at the left limit of each arrival
        right_f, left_f = self._field_scan(marks, dt, self._kick_sizes(left_b), psi0)
        dtype = right_b.dtype
        return torch.cat([right_b, right_f.to(dtype)], dim=-1), torch.cat([left_b, left_f.to(dtype)], dim=-1)

    def get_states(self, marks, timestamps, old_states=None, gaps=None):
        return self.get_states_and_event_left_states(marks, timestamps, old_states=old_states, gaps=gaps)[0]

    def get_event_left_states(self, marks, timestamps, old_states=None, gaps=None):
        return self.get_states_and_event_left_states(marks, timestamps, old_states=old_states, gaps=gaps)[1]

    def get_hidden_h(self, state_values, state_times, timestamps):
        """Head input at absolute query times (timestamp lookup).  Elapsed times
        are differences of the given timestamps, so this path has their
        precision; the likelihood and the sampler use hidden_from_right."""
        if state_times.dim() == 3:
            state_times = state_times.squeeze(-1)
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        n = self.n
        u = super().get_hidden_h(state_values[..., :-n], state_times, timestamps)
        idx = torch.searchsorted(state_times.contiguous(), timestamps.contiguous(), right=True)
        idx = idx.clamp(min=0, max=state_values.shape[1] - 1)
        f_right = state_values[..., -n:].gather(dim=1, index=idx.unsqueeze(-1).expand(-1, -1, n))
        ev_idx = (idx - 1).clamp(min=0, max=state_times.shape[1] - 1)
        prev_t = torch.where(idx > 0, state_times.gather(1, ev_idx), torch.zeros_like(timestamps))
        dt = (timestamps - prev_t).clamp(min=0.0)
        return torch.cat([u, self._decay_field(f_right, dt).to(u.dtype)], dim=-1)

    def hidden_from_right(self, right_states, dts):
        n = self.n
        u = super().hidden_from_right(right_states[..., :-n], dts.to(right_states.dtype))    # [B, M, Q, H]
        f = self._decay_field(right_states[..., -n:].unsqueeze(2), dts)
        return torch.cat([u, f.to(u.dtype)], dim=-1)

    def field_from_right(self, right_states, dts):
        """psi (scale g = 1) at offsets dts [B, M, Q] after right states [B, M, D] -> [B, M, Q, K M] (wide).
        The rate between arrivals depends on the field only, so the survival
        curve of a gap needs no backbone query."""
        return self._decay_field(right_states[..., -self.n:].unsqueeze(2), dts)

    # ------------------------------------------------------------- diagnostics
    def reset_stats(self) -> None:
        self._stats = {}

    def _add(self, acc: Dict[str, torch.Tensor]) -> None:
        for k, v in acc.items():
            self._stats[k] = v if k not in self._stats else self._stats[k] + v

    @torch.no_grad()
    def _window_stats(self, seq, dt, types, typed, sizes, psi0, A, Cb, C, left, right) -> Dict[str, torch.Tensor]:
        """Diagnostics of one window (whole-window operations, on the device of the window)."""
        B, N = dt.shape
        K, M = self.K, self.M
        w = dt.dtype
        dev = dt.device
        p, gd, f = seq["p"].to(dev, w), seq["gd"].to(dev, w), seq["f"].to(dev, w)
        tf = typed.to(w)
        Cd = SimpleNamespace(om=C.om.detach(), sg=C.sg.detach(), q=C.q.detach(), S=C.S, b=C.b.detach(), B=C.B.detach())
        L4 = left.reshape(B, N, K, M)
        R4 = right[:, 1:].reshape(B, N, K, M)
        prev = right[:, :-1].reshape(B, N, K, M)                                   # the state every gap starts from
        one = torch.ones(B, N, device=dev, dtype=w)
        mid = L4 * f.view(B, N, 1, 1)
        n_left, n_mid, n_right = self._stored(one, L4, Cd), self._stored(one, mid, Cd), self._stored(one, R4, Cd)
        e_left = self._energy(L4, Cd)
        ft = f[typed]
        ka = ((A[types] - p @ A) * tf.unsqueeze(-1)).reshape(B, N, K, M)
        kb = ((Cb[types] - p @ Cb) * sizes * tf.unsqueeze(-1)).reshape(B, N, K, M)
        colour_energy = ((L4 @ Cd.S) * L4).sum(dim=-1) / (1.0 + e_left).unsqueeze(-1)       # [B, N, K]
        return {
            "time": dt.sum(),
            "n_arrivals": torch.tensor(float(dt.numel()), device=dev, dtype=w),
            "n_typed": tf.sum(),
            "field_comp": self._gap_field(prev, dt, Cd).sum(),                              # / s
            "stored_click": (n_mid - n_left).sum(), "stored_jump": (n_right - n_mid).sum(), # / s
            "click_flips": (ft < 0).to(w).sum(), "click_small": (ft.abs() < 0.5).to(w).sum(),
            "click_large": (ft.abs() > 2.0).to(w).sum(),
            "click_log_abs": torch.log(ft.abs().clamp_min(1e-300)).sum(),
            "ground_flips": (gd < 0).to(w).sum(), "ground_far": ((gd - 1.0).abs() > 0.5).to(w).sum(),
            "ground_abs_shift": (gd - 1.0).abs().sum(),
            "left_energy": e_left.sum(), "inv_norm": (1.0 / (1.0 + e_left)).sum(),
            "memory_energy": (L4 * L4).sum(dim=(0, 1, 2)),                                  # [M]
            "colour_excitation": colour_energy.sum(dim=(0, 1)),                             # [K]
            "clicks": (F.one_hot(types, K).to(w) * tf.unsqueeze(-1)).sum(dim=(0, 1)),       # [K]
            "kick_table_sq": (ka * ka).sum(dim=(0, 1, 2)), "kick_network_sq": (kb * kb).sum(dim=(0, 1, 2)),   # [M]
        }

    @torch.no_grad()
    def accumulate_head_stats(self, h_left: torch.Tensor) -> None:
        """Share of the references in the rate at event left limits."""
        lam = self.field_rate(self._split(h_left)[1].double())
        ref_rate = self.rate_bounds()[0]
        self._add({"sum_dark_share": (ref_rate / lam).sum(),
                   "sum_log_rate": torch.log(lam).sum(),
                   "n_left": torch.tensor(float(lam.numel()), device=lam.device, dtype=torch.float64)})

    @torch.no_grad()
    def stats_summary(self) -> Dict[str, object]:
        """Diagnostics from the accumulated statistics (collect_stats = True
        while states are computed without gradients).

        n_branch: mean change of the stored arrivals C8 at an arrival, split
        into the click (C6) and the kicks (C7); with the reference rate it
        gives the stationary rate s B / (1 - n_branch).  field_share: share of
        the compensator that the field supplies beyond the references.
        click_*: f of C6 (every colour is multiplied by it): shares of typed
        arrivals with f < 0, |f| < 0.5, |f| > 2, and the mean of log |f|.
        ground_*: g(u) of C4 at the end of a gap (1 = the references did not
        move the ground amplitude): share of gaps with g < 0, with |g - 1| >
        0.5, and the mean of |g - 1|.  memory_energy: mean of sum_c psi_cm^2 at
        event left limits, per memory.  colour_excitation: mean share of the
        norm that colour c holds at event left limits, per colour.
        """
        s = self._stats
        if not s or float(s.get("n_arrivals", 0.0)) <= 0:
            return {}
        n_arr, T = float(s["n_arrivals"]), float(s["time"])
        n_typed = max(float(s["n_typed"]), 1.0)
        gain = float(self.gain())
        ref_rate, ceiling = self.rate_bounds()
        n_click, n_jump = gain * float(s["stored_click"]) / n_arr, gain * float(s["stored_jump"]) / n_arr
        n_branch = n_click + n_jump
        field = gain * float(s["field_comp"])
        out = {
            "model": "mimic6", "colours": int(self.K), "memories": [1.0 / float(o) for o in self.omega],
            "modes": int(self.n), "gain": gain, "dark_rate": ref_rate, "ceiling": ceiling,
            "reference_amplitude": True, "click_rule": bool(self.click),
            "data_rate": n_arr / T if T > 0 else float("nan"),
            "n_branch": n_branch, "n_branch_click": n_click, "n_branch_jump": n_jump,
            "stationary_rate": ref_rate / (1.0 - n_branch) if n_branch < 1 else float("inf"),
            "field_share": field / (field + ref_rate * T) if T > 0 else float("nan"),
            "typed_fraction": float(s["n_typed"]) / n_arr,
            "click_flip_share": float(s["click_flips"]) / n_typed,
            "click_small_share": float(s["click_small"]) / n_typed,
            "click_large_share": float(s["click_large"]) / n_typed,
            "click_mean_log_abs_factor": float(s["click_log_abs"]) / n_typed,
            "ground_flip_share": float(s["ground_flips"]) / n_arr,
            "ground_far_share": float(s["ground_far"]) / n_arr,
            "ground_mean_abs_shift": float(s["ground_abs_shift"]) / n_arr,
            "mean_left_energy": float(s["left_energy"]) / n_arr,
            "mean_inv_norm": float(s["inv_norm"]) / n_arr,
            "memory_energy": (s["memory_energy"] / n_arr).tolist(),
            "colour_excitation": (s["colour_excitation"] / n_arr).tolist(),
            "reference_rates": (gain * self.dark()).tolist(),
            "type_counts": s["clicks"].tolist(),
            "kick_rms_table": torch.sqrt(s["kick_table_sq"] / n_typed).tolist(),
            "kick_rms_network": torch.sqrt(s["kick_network_sq"] / n_typed).tolist(),
        }
        if "n_left" in s and float(s["n_left"]) > 0:
            out["dark_share_at_events"] = float(s["sum_dark_share"] / s["n_left"])
        return out
