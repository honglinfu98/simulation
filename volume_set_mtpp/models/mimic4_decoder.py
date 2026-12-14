"""mimic4 -- one emitter and one detector per event type.

The user's name (2026-12-05) for the arrangement in which the click of
homodyne counting is exact: every event type e has its own emitter (one mode,
its own memory), its own detector with a reference amplitude, and an arrival
of type e is a click of emitter e.  There is no gain.  All equations are those
of homodyne counting with a single detector per emitter (Wiseman and Milburn
1993): detector operator L_e + beta_e with L_e = sqrt(gamma_e) |0><1| on
emitter e, and the Hamiltonian term -i beta_e (L_e - L_e^T) / 2 that comes with
it.  The backbone (S2P2 layers of SS2P2) is read at arrivals only, where it
sets the size of part of the feedback.

    settings   K emitters (one per type).  Emitter e: memory tau_e (learned, between
               1 us and 100 s), omega_e = 1 / tau_e, gamma_e = 2 omega_e; reference
               amplitude beta_e > 0 (learned); q_e = 2 beta_e / sqrt(gamma_e)
    state      a real ray (c_e, x_e) per emitter (ground and excited amplitude),
               stored as the angle theta_e with (c_e, x_e) = (cos theta_e, sin theta_e);
               theta_e = 0 is the empty emitter
    learned    tau_e, beta_e; table a [K, K]; table c [K, K]; kick layer V [K, H]; the backbone

    N1  type rates        rate_e = kappa [ (sqrt(gamma_e) x_e + beta_e c_e)^2 + beta_e^2 x_e^2 ] / (c_e^2 + x_e^2)
    N2  total rate        lambda = sum_e rate_e        marks  p(e | t) = rate_e / lambda
    N3  between arrivals  x_e(u) = x_e exp(-kappa omega_e u)
                          c_e(u) = c_e - q_e (1 - exp(-kappa omega_e u)) x_e
    N4  compensator       sum_e [ kappa beta_e^2 u - log( (c_e(u)^2 + x_e(u)^2) / (c_e^2 + x_e^2) ) ]
    N5  arrival of type e (c_e, x_e) <- (sqrt(gamma_e) x_e + beta_e c_e, beta_e x_e);  the other emitters stay
    N6  feedback          x_j <- x_j + k_j c_j for every emitter j, with
                          k = G(t_i) (1_e - p_i),  G = a^T + diag(b(t_i)) c^T,  b(t_i) = unit * V g(t_i-)
                          p_i = p(. | t_i-) (detached), g = gated backbone output at the left limit
    N7  stored arrivals   N = sum_e log( (c_e^2 + x_e^2) / (c_e - q_e x_e)^2 ): it falls between arrivals
                          at the rate lambda - kappa sum_e beta_e^2, so the stationary rate is
                          kappa sum_e beta_e^2 / (1 - nu) with nu the mean change of N at an arrival

N1, N3 and N5 are the click rate, the evolution without a click and the state
after a click of the detector operator L_e + beta_e; N4 is minus the log of
the norm that N3 leaves, so the likelihood needs no numerical integral.  One
detector per emitter leaves no room for the balanced arrangement of mimic3
(its condition (2a)): the reference moves the ground amplitude between
arrivals (the second line of N3), the type rates carry their interference
term into the total (N2), and the total rate can rise inside a gap.  In the
gauge c_e = 1 the click N5 is x_e <- x_e / (1 + sqrt(gamma_e) x_e / beta_e),
the rule M6h of mimic3 for the emitter that clicked alone.

N6 is feedback: the theory allows any operation conditioned on the record.
It has the form of mimic3's centred jumps (7a), now one kick per emitter:
additive in x_j / c_j, mean zero under the model's own type distribution.
An arrival without a scored type has no detector: it changes no emitter and
kicks nothing (its time is scored with the total rate).

kappa is the clock of the emitters: 1 in training.  For simulation it is the
calibrated factor (model._sim_rate_k).  It multiplies the rates AND the decay
(gamma_e and beta_e^2 both times kappa), so the simulated system is again a
set of emitters under N1 to N5; a multiplier on the rates alone would be a
gain, i.e. more emitters than detector labels.

Computation.  The kick of arrival i needs p at its left limit, which depends
on every earlier kick: a sequential pass without gradients (as in mimic2).
With gradients the states are then rebuilt in parallel with p fixed: per
emitter, N3, N5 and N6 are 2 x 2 matrices acting on (c_e, x_e) (N5 divided by
beta_e is the shear c += (sqrt(gamma_e) / beta_e) x), and their running
products come from a doubling scan.  Unlike mimic3, the click carries
gradients (to beta_e and tau_e).

State layout (K extra columns after the backbone's):
    right (packed) : [backbone packed ((2L-1) H) | theta (K)]
    left / query   : [u (H)                      | theta (K)]
old_states forms accepted:  [B, L, H] (emitters start empty),
    [B, L*H + K] (TBPTT / stateful-validation carry), [B, (2L-1)*H + K].
"""
from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2p2_decoder import SS2P2SetDecoder

MEMORY_RANGE = (1e-6, 100.0)   # seconds: the range of mimic3's memories
RATE_FLOOR = 1e-12
MEM_UNIT = 4.0                 # log tau_e = log tau0_e + MEM_UNIT * mem_raw_e
REF_UNIT = 1.0                 # log beta_e = log beta0_e + REF_UNIT * ref_raw_e
STORED_FLOOR = 1e-6            # floor of |c - q x| / |(c, x)| in the stored arrivals N7 (diagnostics only)


def mimic4_init_scales(type_rates: Optional[Sequence[float]], rate: float, n_types: int,
                       memory_range: Sequence[float] = MEMORY_RANGE, branch_table: float = 0.1,
                       branch_network: float = 0.3, hidden: int = 64,
                       rate_floor_share: float = 1e-5, memory_start: float = 0.0) -> Dict[str, object]:
    """Starting memories, reference rates and kick units, one value per emitter.

    type_rates: arrivals per second of every scored type on the training
    split (None: the data rate split evenly).  A type that is absent there is
    given the share `rate_floor_share` of the data rate.

    Memory tau_j: the mean time between two arrivals of the type, inside the
    memory range (memory_start = 0), or the same value memory_start (seconds)
    for every emitter.  Each emitter learns its memory from there.

    Kicks.  Near the empty state a kick k on emitter j adds (1 + q_j^2) k^2
    stored arrivals on average (N7 to second order; the first-order term
    2 q_j k has mean zero for a centred kick).  Emitter j emits type j only,
    so of the arrivals the kicks trigger it has to hold the share of type j:
    the table starts with (1 + q_j^2) Var(k_j) = branch_table * share_j and
    the network with branch_network * share_j.  The units are per emitter
    (column of a, entry of the kick sizes).  With tau_j = 1 / rate_j the
    excitation x_j^2 that these kicks keep standing is then the same for
    every emitter, about (branch_table + branch_network) / (2 (1 + q_j^2)).

    Reference rate beta_j^2: the click of N5 takes stored arrivals out again,
    about 4 (x_j / c_j)^2 per click of emitter j, i.e. the share
    2 rate_j tau_j / (1 + q_j^2) of what the kicks put there (at most all of
    it).  What is left is the starting branching ratio nu, and the reference
    supplies the rest of the type's rate, beta_j^2 = (1 - nu) rate_j.  nu
    depends on q_j and so on beta_j: a few fixed-point steps.
    """
    m = max(float(rate), 1e-6)
    r = [m / n_types] * n_types if type_rates is None else [max(float(x), 0.0) for x in type_rates]
    if len(r) != n_types:
        raise ValueError(f"type_rates has {len(r)} entries, vocabulary has {n_types}")
    floor = m * float(rate_floor_share)
    r = [max(x, floor) for x in r]
    total = sum(r)
    share = [x / total for x in r]
    lo, hi = float(memory_range[0]), float(memory_range[1])
    if memory_start and float(memory_start) > 0:
        tau = [min(max(float(memory_start), lo), hi)] * n_types
    else:
        tau = [min(max(1.0 / x, lo), hi) for x in r]
    nu_jump = float(branch_table) + float(branch_network)
    ref_share = 1.0 - nu_jump
    for _ in range(50):
        q2 = [2.0 * ref_share * x * t for x, t in zip(r, tau)]                  # q_j^2 = 4 beta_j^2 / gamma_j
        kept = [max(0.0, 1.0 - 2.0 * x * t / (1.0 + q)) for x, t, q in zip(r, tau, q2)]
        nu = nu_jump * sum(sh * k for sh, k in zip(share, kept))
        ref_share = min(max(1.0 - nu, 0.05), 1.0)
    q2 = [2.0 * ref_share * x * t for x, t in zip(r, tau)]
    kick_var = 0.114 * 2.0 * hidden / (hidden + n_types)       # E[(V g)_j^2] of a fresh kick layer (xavier V [K, H], gated g)
    return {"memories": tau, "reference_rates": [ref_share * x for x in r],
            "alpha": [math.sqrt(float(branch_table) * sh / (1.0 + q)) for sh, q in zip(share, q2)],
            "kick_unit": [math.sqrt(float(branch_network) * sh / ((1.0 + q) * kick_var)) for sh, q in zip(share, q2)],
            "branching_start": nu, "reference_share": ref_share, "memory_start": float(memory_start or 0.0)}


class Mimic4Decoder(SS2P2SetDecoder):
    is_mimic4 = True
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
        memory_range: Sequence[float] = MEMORY_RANGE,
        branch_table: float = 0.1,
        branch_network: float = 0.3,
        time_quantum: float = 1e-6,
        memory_start: float = 0.0,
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
        # SS2P2's rate head and mark head are replaced by the emitters.
        del self.rate_w, self.raw_scale, self.mark
        K = self.K
        self.n = K                         # field columns of the packed state: one angle per emitter
        self.carry_extra_dim = K
        self.time_quantum = float(time_quantum or 0.0)
        lo, hi = float(memory_range[0]), float(memory_range[1])
        if not 0.0 < lo < hi:
            raise ValueError(f"memory range must be 0 < min < max, got {memory_range}")
        self.memory_range = (lo, hi)
        sc = mimic4_init_scales(type_rates, target_rate, K, (lo, hi), branch_table, branch_network,
                                hidden=self.recurrent_hidden_size, memory_start=memory_start)
        self.init_scales = dict(sc)
        self.register_buffer("log_tau0", torch.tensor([math.log(t) for t in sc["memories"]], dtype=torch.float64))
        self.register_buffer("log_ref0", torch.tensor([0.5 * math.log(r) for r in sc["reference_rates"]],
                                                      dtype=torch.float64))
        self.register_buffer("alpha", torch.tensor(sc["alpha"], dtype=torch.float32))          # [K] units of the table a, per emitter
        self.register_buffer("kick_unit", torch.tensor(sc["kick_unit"], dtype=torch.float32))  # [K] units of the kick sizes b
        self.mem_raw = nn.Parameter(torch.zeros(K))
        self.ref_raw = nn.Parameter(torch.zeros(K))
        # a [K, K]: row = type that arrived, column = emitter that is kicked (N6)
        self.amp_raw = nn.Parameter(torch.randn(K, K))
        # c [K, K]: the same, multiplied by the kick size the backbone sets for that emitter
        self.bg_table = nn.Parameter(torch.randn(K, K))
        self.kick = nn.Linear(self.recurrent_hidden_size, K)
        nn.init.xavier_uniform_(self.kick.weight)
        nn.init.zeros_(self.kick.bias)
        self.clock = 1.0                   # kappa: 1 in training; set by the sampler for calibrated rollouts
        self.collect_stats = False
        self._stats: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- parameters
    @staticmethod
    def _wide(device) -> torch.dtype:
        return torch.float32 if device.type == "mps" else torch.float64

    def memories(self) -> torch.Tensor:
        """tau_e, [K] (wide), inside the memory range."""
        w = self._wide(self.mem_raw.device)
        lo, hi = self.memory_range
        lt = self.log_tau0.to(w) + MEM_UNIT * self.mem_raw.to(w)
        return torch.exp(lt.clamp(min=math.log(lo), max=math.log(hi)))

    def reference_amplitudes(self) -> torch.Tensor:
        """beta_e > 0, [K] (wide).  The rates do not change when beta_e and x_e
        change sign together, so the sign carries no meaning and is fixed."""
        w = self._wide(self.ref_raw.device)
        return torch.exp(self.log_ref0.to(w) + REF_UNIT * self.ref_raw.to(w))

    def dark(self) -> torch.Tensor:
        """beta_e^2, [K]: the rate of type e when its emitter is empty (clock 1)."""
        b = self.reference_amplitudes()
        return b * b

    def amplitudes(self) -> torch.Tensor:
        """a, [K, K]: row e is what an arrival of type e adds to x_j / c_j of every emitter j
        (column j in units of alpha_j)."""
        return self.amp_raw * self.alpha.to(self.amp_raw.dtype)

    def _params(self, dtype=None) -> SimpleNamespace:
        """om = kappa omega, sg = sqrt(gamma), b = beta, q = 2 beta / sqrt(gamma),
        r0 = sqrt(gamma) / beta, all [K] in wide precision.  kappa scales the
        decay (om) and the rates (clock); q and r0 do not depend on it."""
        tau = self.memories()
        b = self.reference_amplitudes()
        if dtype is not None:
            tau, b = tau.to(dtype), b.to(dtype)
        sg = torch.sqrt(2.0 / tau)
        k = float(self.clock)
        return SimpleNamespace(om=k / tau, sg=sg, b=b, q=2.0 * b / sg, r0=sg / b, clock=k)

    def snap_gaps(self, gaps: torch.Tensor) -> torch.Tensor:
        """Observed gaps rounded to the feed's clock tick (no-op when time_quantum = 0)."""
        if self.time_quantum <= 0:
            return gaps
        return torch.round(gaps / self.time_quantum) * self.time_quantum

    # ------------------------------------------------------------- one emitter, elementwise
    @staticmethod
    def _flow(c: torch.Tensor, x: torch.Tensor, dt: torch.Tensor, P: SimpleNamespace):
        """N3: (c, x) [..., K] after elapsed time dt [...] without a click."""
        e = dt.clamp(min=0.0).unsqueeze(-1) * P.om
        return c - P.q * (-torch.expm1(-e)) * x, x * torch.exp(-e)

    @staticmethod
    def _rates_cx(c: torch.Tensor, x: torch.Tensor, P: SimpleNamespace) -> torch.Tensor:
        """N1 for a state of any norm, [..., K]."""
        amp = P.sg * x + P.b * c
        bx = P.b * x
        return P.clock * (amp * amp + bx * bx) / (c * c + x * x) + RATE_FLOOR

    def _cx(self, theta: torch.Tensor):
        th = theta.to(self._wide(theta.device))
        return torch.cos(th), torch.sin(th)

    # ------------------------------------------------------------- heads
    def _split(self, h: torch.Tensor):
        H = self.recurrent_hidden_size
        if h.shape[-1] != H + self.n:
            raise ValueError(f"head input has width {h.shape[-1]}, expected {H + self.n} ([u | theta]); "
                             f"was the state built by another decoder?")
        return h[..., :H], h[..., H:]

    def field_type_rates(self, theta: torch.Tensor) -> torch.Tensor:
        """rate_e for emitter angles theta [..., K] -> [..., K]  (N1, with the clock).
        Wide precision whatever the input, returned in the input's dtype."""
        c, x = self._cx(theta)
        return self._rates_cx(c, x, self._params(c.dtype)).to(theta.dtype)

    def field_rate(self, theta: torch.Tensor) -> torch.Tensor:
        """lambda for emitter angles theta [..., K] -> [...]  (N2)."""
        c, x = self._cx(theta)
        return self._rates_cx(c, x, self._params(c.dtype)).sum(dim=-1).to(theta.dtype)

    def ground_intensity(self, h: torch.Tensor) -> torch.Tensor:
        return self.field_rate(self._split(h)[1])

    def mark_score(self, h: torch.Tensor, state_features=None) -> torch.Tensor:
        """log rate_e: softmax of it is p(e | t) = rate_e / lambda (N2)."""
        return torch.log(self.field_type_rates(self._split(h)[1]))

    def rate_band(self):
        """(lowest, highest) rate of every emitter over its states, [K] each:
        beta^2 + gamma/2 -+ sqrt(gamma^2/4 + beta^2 gamma), times the clock."""
        P = self._params()
        g = P.sg * P.sg
        mid = P.b * P.b + 0.5 * g
        A = torch.sqrt(0.25 * g * g + P.b * P.b * g)
        return P.clock * (mid - A), P.clock * (mid + A)

    def rate_bounds(self):
        """(rate of the references alone, ceiling of lambda): kappa sum_e beta_e^2
        and the sum of the emitters' highest rates.  The first is the rate with
        every emitter empty and the base of N7; it is not a floor of lambda
        (an emitter whose field works against its reference emits less)."""
        P = self._params()
        return float(P.clock * (P.b * P.b).sum()), float(self.rate_band()[1].sum())

    def local_rate_bound(self, c: torch.Tensor, x: torch.Tensor, P: Optional[SimpleNamespace] = None) -> torch.Tensor:
        """Supremum of lambda over the REST of the gap for states (c, x) [..., K]
        -> [...].  Without a click the point (c, x) of an emitter moves on a
        straight line towards (c - q x, 0), so its angle is monotone, and its
        rate is beta^2 + gamma/2 + A sin(2 theta - delta): the supremum over
        the rest of the path is the emitter's highest rate if the path still
        crosses the direction of that rate, and the larger end value
        otherwise.  The sum over emitters bounds lambda; it is what Ogata
        thinning needs, since lambda itself can rise inside a gap."""
        P = P or self._params(c.dtype)
        g = P.sg * P.sg
        now = self._rates_cx(c, x, P)
        A = torch.sqrt(0.25 * g * g + P.b * P.b * g)
        top = P.clock * (P.b * P.b + 0.5 * g + A) + RATE_FLOOR
        th_max = 0.25 * math.pi + 0.5 * torch.atan2(0.5 * g, P.b * P.sg)          # angle of the highest rate (mod pi)
        s, co = torch.sin(th_max), torch.cos(th_max)
        c_inf = c - P.q * x
        den = x * (co - P.q * s)
        ok = den.abs() > 0
        frac = torch.where(ok, c_inf * s / torch.where(ok, den, torch.ones_like(den)), torch.full_like(den, -1.0))
        cross = (frac > -1e-9) & (frac < 1.0 + 1e-9)       # the path point (c_inf + q x f, x f), f in (0, 1], is on that direction
        end = torch.maximum(now, P.clock * P.b * P.b + RATE_FLOOR)
        return torch.where(cross, top, end).sum(dim=-1)

    def stored_arrivals(self, theta: torch.Tensor) -> torch.Tensor:
        """N7 for emitter angles theta [..., K] -> [...] (wide).  |c - q x| is
        floored at STORED_FLOOR: on the ray c = q x the emitter does not relax
        without a click and N has no finite value."""
        c, x = self._cx(theta)
        P = self._params(c.dtype)
        return self._stored_cx(c, x, P).sum(dim=-1)

    @staticmethod
    def _stored_cx(c, x, P):
        n2 = c * c + x * x
        ci = (c - P.q * x) ** 2
        return torch.log(n2 / torch.maximum(ci, (STORED_FLOOR ** 2) * n2))

    # ------------------------------------------------------------- field dynamics
    def _decay_field(self, theta: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """N3 on angles: theta [..., K] after elapsed time dt [...] (wide)."""
        c, x = self._cx(theta)
        c, x = self._flow(c, x, dt.to(c.dtype), self._params(c.dtype))
        return torch.atan2(x, c)

    def closed_gap_compensators(self, right_states: torch.Tensor, gaps: torch.Tensor,
                                scale: float = 1.0) -> torch.Tensor:
        """N4: int_0^gap lambda du in closed form.  right_states [..., D] packed
        right states (or just the angles, [..., K]); gaps [...] >= 0.  Returns [...].
        The clock is the decoder's (`scale` is kept for the interface of mimic2
        and must be 1: a multiplier on the compensator alone would be a gain)."""
        if float(scale) != 1.0:
            raise ValueError("mimic4 has no rate multiplier; set decoder.clock for a calibrated clock")
        c, x = self._cx(right_states[..., -self.n:])
        w = c.dtype
        P = self._params(w)
        g = gaps.to(w).clamp(min=0.0)
        e = g.unsqueeze(-1) * P.om
        q1 = P.q * (-torch.expm1(-e))
        # (c - q1 x)^2 + (x d)^2 - 1 for a unit state, without cancellation for short gaps
        delta = -2.0 * q1 * c * x + q1 * q1 * x * x + x * x * torch.expm1(-2.0 * e)
        field = -torch.log1p(delta.clamp(min=-1.0 + 1e-300)).sum(dim=-1)
        return (P.clock * (P.b * P.b).sum() * g + field).to(gaps.dtype)

    def _kick_sizes(self, u_left: torch.Tensor) -> torch.Tensor:
        """b(t_i) [.., K]: kick sizes from the backbone output at the left limit of an arrival."""
        g = torch.sigmoid(self.gate(u_left)) * torch.tanh(u_left)
        return self.kick(g) * self.kick_unit.to(u_left.dtype)

    @torch.no_grad()
    def _sequential(self, d, q1, types, typed, sizes, c, x, A, C, P):
        """The emitters over a window, arrival by arrival (no gradients, CPU).

        d, q1 [B, N, K]: exp(-kappa omega dt) and q (1 - d) of every gap;
        types, typed [B, N]; sizes [B, N, K]; (c, x) [B, K] the state the
        window starts from.  Per arrival: N3, p from N1 at the left limit, the
        click N5 on the emitter of the type that arrived (as the shear
        c += r0 x, which is N5 divided by beta), the kicks N6.  Returns
        p [B, N, K] and the left / right states (cl, xl, cr, xr, rays of any
        norm), all on the CPU.

        A validation walk is this loop and little else, so it is kept short:
        the per-arrival inputs are split into views once, the outputs are
        stacked once, and the states are rescaled every eighth arrival only
        (a ray has no scale; the rates divide by the norm).
        """
        B, N, K = d.shape
        cpu = torch.device("cpu")
        w = d.dtype
        c, x = c.to(cpu, w), x.to(cpu, w)
        A, C = A.to(cpu, w), C.to(cpu, w)
        sg, b, r0 = P.sg.detach().to(cpu, w), P.b.detach().to(cpu, w), P.r0.detach().to(cpu, w)
        types = types.to(cpu)
        typed = typed.to(cpu).bool()
        d_s, q1_s, size_s = d.to(cpu).unbind(1), q1.to(cpu).unbind(1), sizes.to(cpu, w).unbind(1)
        click_s = (F.one_hot(types, K).bool() & typed.unsqueeze(-1)).unbind(1)       # the emitter that clicks
        typed_s = typed.to(w).unsqueeze(-1).unbind(1)                                # [B, 1] each
        AC = torch.cat([A, C], dim=1)                                                # one product for both tables
        Asel_s, Csel_s = A[types].unbind(1), C[types].unbind(1)
        ps, cls, xls, crs, xrs = [], [], [], [], []
        for i in range(N):
            c = c - q1_s[i] * x                                  # N3
            x = x * d_s[i]
            cls.append(c); xls.append(x)
            amp = sg * x + b * c                                 # N1
            bx = b * x
            rel = (amp * amp + bx * bx) / (c * c + x * x) + RATE_FLOOR
            p = rel / rel.sum(dim=-1, keepdim=True)
            ps.append(p)
            c = torch.where(click_s[i], c + r0 * x, c)           # N5 (divided by beta)
            pAC = p @ AC
            k = ((Asel_s[i] - pAC[:, :K]) + (Csel_s[i] - pAC[:, K:]) * size_s[i]) * typed_s[i]      # N6
            x = x + k * c
            crs.append(c); xrs.append(x)
            if i % 8 == 7:
                n2 = c * c + x * x
                if not bool((n2 > 0).all()):                     # only on the ray c = q x with d underflown
                    dead = n2 <= 0
                    c, n2 = torch.where(dead, torch.ones_like(c), c), torch.where(dead, torch.ones_like(n2), n2)
                nrm = torch.sqrt(n2)
                c, x = c / nrm, x / nrm
        st = lambda parts: torch.stack(parts, dim=1)
        cl, xl, cr, xr = st(cls), st(xls), st(crs), st(xrs)
        for cc in (cl, cr):                                      # a state lost to underflow: the empty emitter
            dead = (cc == 0) & ((xl if cc is cl else xr) == 0)
            if bool(dead.any()):
                cc[dead] = 1.0
        return {"p": st(ps), "cl": cl, "xl": xl, "cr": cr, "xr": xr}

    @torch.no_grad()
    def _window_stats(self, seq, d, q1, types, typed, sizes, c0, x0, A, C, P) -> Dict[str, torch.Tensor]:
        """Diagnostics of one window from the states of the sequential pass
        (everything on the CPU, whole-window operations)."""
        cpu = torch.device("cpu")
        w = d.dtype
        d, q1, sizes = d.to(cpu), q1.to(cpu), sizes.to(cpu, w)
        A, C = A.to(cpu, w), C.to(cpu, w)
        types, typed = types.to(cpu), typed.to(cpu)
        Pc = SimpleNamespace(q=P.q.detach().to(cpu, w))
        r0 = P.r0.detach().to(cpu, w)
        p, cl, xl, cr, xr = seq["p"], seq["cl"], seq["xl"], seq["cr"], seq["xr"]
        K = cl.shape[-1]
        tf = typed.to(w).unsqueeze(-1)
        m = F.one_hot(types, K).bool() & typed.bool().unsqueeze(-1)                  # the emitter that clicked
        cr_prev = torch.cat([c0.to(cpu, w).unsqueeze(1), cr[:, :-1]], dim=1)        # the state every gap starts from
        xr_prev = torch.cat([x0.to(cpu, w).unsqueeze(1), xr[:, :-1]], dim=1)
        n2 = (cr_prev - q1 * xr_prev) ** 2 + (xr_prev * d) ** 2                      # what N3 leaves of its norm
        r2 = cr_prev * cr_prev + xr_prev * xr_prev
        ok = n2 > 0
        field_comp = -torch.log(torch.where(ok, n2 / r2, torch.ones_like(n2))).sum()
        n_left = self._stored_cx(cl, xl, Pc)
        den = cl + r0 * xl
        f = (cl / torch.where(den == 0, torch.full_like(den, 1e-300), den))[m]       # x/c after the click over before
        c_mid = torch.where(m, den, cl)                                              # N5 (divided by beta); x stays
        n_mid = self._stored_cx(c_mid, xl, Pc)
        ka = (A[types] - p @ A) * tf
        kb = (C[types] - p @ C) * sizes * tf
        n_right = self._stored_cx(cr, xr, Pc)
        return {"field_comp": field_comp,
                "stored_click": (n_mid - n_left).sum(), "stored_jump": (n_right - n_mid).sum(),
                "click_flips": (f < 0).to(w).sum(), "click_small": (f.abs() < 0.5).to(w).sum(),
                "click_large": (f.abs() > 2.0).to(w).sum(),
                "click_log_abs": torch.log(f.abs().clamp_min(1e-300)).sum(),
                "excitation": (xl * xl / (cl * cl + xl * xl)).sum(dim=(0, 1)), "clicks": m.to(w).sum(dim=(0, 1)),
                "kick_table_sq": (ka * ka).sum(dim=(0, 1)), "kick_network_sq": (kb * kb).sum(dim=(0, 1))}

    @staticmethod
    def _prefix_products(a, b, c, d):
        """Running products P_i = T_i T_{i-1} ... T_1 of 2 x 2 matrices
        T_i = [[a_i, b_i], [c_i, d_i]], each entry [B, N, K] (Hillis-Steele
        doubling, log2 N steps).  After every step each product is divided by
        its largest entry: the states are rays, so the scale does not matter,
        and it keeps a long run of shears from overflowing."""
        n, shift = a.shape[1], 1
        tiny = torch.finfo(a.dtype).tiny
        while shift < n:
            ap = F.pad(a[:, :-shift], (0, 0, shift, 0), value=1.0)
            bp = F.pad(b[:, :-shift], (0, 0, shift, 0), value=0.0)
            cp = F.pad(c[:, :-shift], (0, 0, shift, 0), value=0.0)
            dp = F.pad(d[:, :-shift], (0, 0, shift, 0), value=1.0)
            na, nb = a * ap + b * cp, a * bp + b * dp
            nc, nd = c * ap + d * cp, c * bp + d * dp
            s = torch.maximum(torch.maximum(na.abs(), nb.abs()), torch.maximum(nc.abs(), nd.abs())).detach()
            s = s.clamp_min(tiny)
            a, b, c, d = na / s, nb / s, nc / s, nd / s
            shift *= 2
        return a, b, c, d

    def _field_scan(self, marks, dt, sizes, theta0):
        """Left / right limits of the emitter angles over a window.  dt [B, N]
        (wide), sizes [B, N, K].  Returns right [B, N+1, K] (index 0 = the
        carried angles) and left [B, N, K], in wide precision."""
        B, N = dt.shape
        K = self.K
        w = dt.dtype
        P = self._params(w)
        e = dt.unsqueeze(-1) * P.om                                                 # [B, N, K]
        d = torch.exp(-e)
        q1 = P.q * (-torch.expm1(-e))
        mf = marks.float()
        typed = mf.sum(dim=-1) > 0                                                  # [B, N]
        types = mf.argmax(dim=-1)                                                   # scored type
        A = self.amplitudes().to(w)
        C = self.bg_table.to(w)
        sizes = sizes.to(w)
        if theta0 is None:
            th0 = dt.new_zeros(B, K)
        else:
            th0 = theta0.to(w)
        c0, x0 = torch.cos(th0), torch.sin(th0)
        seq = self._sequential(d.detach(), q1.detach(), types, typed, sizes.detach(), c0.detach(), x0.detach(),
                               A.detach(), C.detach(), P)
        if torch.is_grad_enabled():
            # the same recursion with p fixed, as running products of 2 x 2 matrices:
            # right_i = S_i U_i N_i right_{i-1},  N = [[1, -q1], [0, d]],  U = [[1, r0], [0, 1]] at a click,
            # S = [[1, 0], [k, 1]]
            p = seq["p"].to(device=dt.device, dtype=w)
            tf = typed.to(w).unsqueeze(-1)
            k = ((A[types] - p @ A) + (C[types] - p @ C) * sizes) * tf              # [B, N, K]
            click = F.one_hot(types, K).to(w) * tf
            a12 = click * (P.r0 * d) - q1
            pa, pb, pc, pd = self._prefix_products(torch.ones_like(d), a12, k, k * a12 + d)
            c0u, x0u = c0.unsqueeze(1), x0.unsqueeze(1)
            cr, xr = pa * c0u + pb * x0u, pc * c0u + pd * x0u
            dead = (cr == 0) & (xr == 0)
            if bool(dead.any()):
                cr = torch.where(dead, torch.ones_like(cr), cr)
            cr_prev = torch.cat([c0u, cr[:, :-1]], dim=1)
            xr_prev = torch.cat([x0u, xr[:, :-1]], dim=1)
            cl, xl = cr_prev - q1 * xr_prev, d * xr_prev
            dead = (cl == 0) & (xl == 0)
            if bool(dead.any()):
                cl = torch.where(dead, torch.ones_like(cl), cl)
        else:
            cl, xl = seq["cl"].to(dt.device), seq["xl"].to(dt.device)
            cr, xr = seq["cr"].to(dt.device), seq["xr"].to(dt.device)
        left = torch.atan2(xl, cl)
        right = torch.cat([th0.unsqueeze(1), torch.atan2(xr, cr)], dim=1)
        if self.collect_stats:
            acc = self._window_stats(seq, d.detach(), q1.detach(), types, typed, sizes.detach(), c0.detach(),
                                     x0.detach(), A.detach(), C.detach(), P)
            acc = {k_: v.to(dt.device) for k_, v in acc.items()}
            acc.update({"time": dt.sum(),
                        "n_arrivals": torch.tensor(float(dt.numel()), device=dt.device, dtype=w),
                        "n_typed": typed.to(w).sum()})
            self._add(acc)
        return right, left

    # ------------------------------------------------------------- state plumbing
    def _unpack_old(self, old_states):
        base_old, theta0 = None, None
        if old_states is not None:
            L, H, n = self.num_layers, self.recurrent_hidden_size, self.n
            if old_states.dim() == 3:
                base_old = old_states
            elif old_states.shape[-1] in (L * H + n, (2 * L - 1) * H + n):
                theta0 = old_states[:, -n:]
                base_old = old_states[:, : L * H].reshape(-1, L, H)
            else:
                raise ValueError(f"mimic4 old_states shape {tuple(old_states.shape)} unrecognized")
        return base_old, theta0

    def get_states_and_event_left_states(self, marks, timestamps, old_states=None, gaps=None):
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        base_old, theta0 = self._unpack_old(old_states)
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
        right_f, left_f = self._field_scan(marks, dt, self._kick_sizes(left_b), theta0)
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
        """Emitter angles at offsets dts [B, M, Q] after right states [B, M, D] -> [B, M, Q, K] (wide).
        The rate between arrivals depends on the emitters only, so the survival
        curve of a gap needs no backbone query."""
        return self._decay_field(right_states[..., -self.n:].unsqueeze(2), dts)

    # ------------------------------------------------------------- diagnostics
    def reset_stats(self) -> None:
        self._stats = {}

    def _add(self, acc: Dict[str, torch.Tensor]) -> None:
        for k, v in acc.items():
            self._stats[k] = v if k not in self._stats else self._stats[k] + v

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

        n_branch: mean change of the stored arrivals N7 at an arrival, split
        into the click (N5) and the kicks (N6); with the reference rate it
        gives the stationary rate ref / (1 - n_branch).  field_share: share of
        the compensator that the emitters supply beyond their references.
        click_*: for the emitter that clicked, f = (x/c after) / (x/c before):
        shares of typed arrivals with f < 0, |f| < 0.5, |f| > 2, and the mean
        of log |f|.  Per-emitter lists have K entries in vocabulary order.
        """
        s = self._stats
        if not s or float(s.get("n_arrivals", 0.0)) <= 0:
            return {}
        n_arr, T = float(s["n_arrivals"]), float(s["time"])
        n_typed = max(float(s["n_typed"]), 1.0)
        ref_rate, ceiling = self.rate_bounds()
        n_click, n_jump = float(s["stored_click"]) / n_arr, float(s["stored_jump"]) / n_arr
        n_branch = n_click + n_jump
        field = float(s["field_comp"])
        lo, hi = self.rate_band()
        out = {
            "model": "mimic4", "emitters": int(self.K), "gain": 1.0, "clock": float(self.clock),
            "dark_rate": ref_rate, "ceiling": ceiling,
            "reference_amplitude": True, "click_rule": True,
            "data_rate": n_arr / T if T > 0 else float("nan"),
            "n_branch": n_branch, "n_branch_click": n_click, "n_branch_jump": n_jump,
            "stationary_rate": ref_rate / (1.0 - n_branch) if n_branch < 1 else float("inf"),
            "field_share": field / (field + ref_rate * T) if T > 0 else float("nan"),
            "typed_fraction": float(s["n_typed"]) / n_arr,
            "click_flip_share": float(s["click_flips"]) / n_typed,
            "click_small_share": float(s["click_small"]) / n_typed,
            "click_large_share": float(s["click_large"]) / n_typed,
            "click_mean_log_abs_factor": float(s["click_log_abs"]) / n_typed,
            "mean_excitation": float(s["excitation"].sum()) / n_arr,          # sum_e x_e^2 at event left limits
            "memories": self.memories().tolist(),
            "reference_rates": self.dark().tolist(),
            "rate_band_low": lo.tolist(), "rate_band_high": hi.tolist(),
            "excitation": (s["excitation"] / n_arr).tolist(),
            "type_counts": s["clicks"].tolist(),
            "kick_rms_table": torch.sqrt(s["kick_table_sq"] / n_typed).tolist(),
            "kick_rms_network": torch.sqrt(s["kick_network_sq"] / n_typed).tolist(),
        }
        if "n_left" in s and float(s["n_left"]) > 0:
            out["dark_share_at_events"] = float(s["sum_dark_share"] / s["n_left"])
        return out
