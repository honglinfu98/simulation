"""mimic2 -- the photon-counting rate law on the SS2P2 backbone.

The rate is a squared amplitude, each event type reads the amplitudes through
its own analyser, and the decay between arrivals is tied to the rate, so the
compensator is a difference of logs (no numerical integral).

    settings   n = R + P modes, memories 1/omega_j, gamma_j = 2 omega_j
    state      psi = [ Z (R) | B (P) ]
    learned    Q [K, n] with orthonormal columns; dark counts d_e > 0, d = sum_e d_e;
               gain s > 0; amplitude table A [K, R]; kick matrix V [P, H]; the backbone

    M1  analysers         l_e = Q[e, :] * sqrt(gamma)        sum_e l_e l_e^T = diag(gamma)
    M2  between arrivals  psi_j(t_i + u) = psi_j(t_i+) exp(-omega_j u)
    M3  type rates        rate_e = s [ (l_e . psi)^2 / (1 + |psi|^2) + d_e ]
    M4  total rate        lambda = sum_e rate_e = s [ sum_j gamma_j psi_j^2 / (1 + |psi|^2) + d ]
    M5  marks             p(e | t) = rate_e / lambda
    M6  at arrival i      Z <- Z + a_{e_i} - abar(t_i),  abar = sum_e p(e | t_i) a_e   (p detached)
                          B <- B + V g(t_i+)             g = gated backbone output just after i
    M7  compensator       s [ log((1 + |psi(t_i+)|^2) / (1 + |psi(t_{i+1}-)|^2)) + d (t_{i+1} - t_i) ]
    M9  ceiling           lambda < s (gamma_max + d)
    M10 sampling          solve M7 = Exp(1) for the next arrival time, draw e from M5, apply M6

Centred background (bg_centre=True, added 2026-11-30; off by default).  The
kick above has a non-zero mean given the past, so kicks stored in one mode add
in amplitude and the energy k arrivals leave grows like k^2.  The centred form
replaces the background line of M6 by

    M6c                   B <- B + (c_{e_i} - cbar(t_i)) * V g(t_i-),   cbar = sum_e p(e | t_i) c_e   (p detached)

with a learned table c [K, P], the product taken mode by mode, and g read at
the LEFT limit of the arrival (the state the arrival finds).  Like the channel
jump it has mean zero given the past, so E|B + kick|^2 = |B|^2 + E|kick|^2:
energy, and with it the triggered arrivals, add linearly in the count.  The
backbone still sets the size of the kick.  Untyped arrivals do not kick.

Reference amplitude (reference=True, added 2026-12-03; off by default).  M3
reads the field through a square, which cannot tell an excess from a deficit
in a centred mode that holds many arrivals, so the direction of the flow is
lost beyond about 0.1 s.  With a reference amplitude beta_e superposed on the
field before each detector (homodyne detection, jump operator L_e + beta_e)
the type rates become

    M3h  type rates        rate_e = s [ ((l_e . psi)^2 + 2 beta_e l_e . psi) / (1 + |psi|^2) + beta_e^2 ]
         condition         sum_e beta_e l_e = 0
    M4   as before with    d_e = beta_e^2,  d = |beta|^2

The condition makes the products beta_e l_e . psi cancel in the total, so M2,
M4, M7, M9 and the thinning bound hold as written; the products only move
arrivals between types, and they are linear in the field.  beta is the part
of a free vector (`ref_raw` times the fixed unit `ref_unit`) orthogonal to
the columns of Q, so the condition holds by construction.  The dark counts are then the counts of the reference
alone and `log_dark` does not exist.  rate_e is computed as
s [ ((l_e . psi + beta_e)^2 + beta_e^2 |psi|^2) / (1 + |psi|^2) ], a sum of
squares, plus the numerical floor s * DARK_FLOOR.  The frame Q is factorised
in wide precision in this mode, so that the condition holds to rounding of
the wide type whatever the precision of the parameters.

State after a click (backaction=True, added 2026-12-03; off by default in this
class, switched on by train.py whenever --mimic2-reference is given).  M3h is
the click rate of homodyne counting with a finite reference (Wiseman and
Milburn 1993): Psi = (1, psi), detector e has the operator L_e + beta_e with
L_e = |0><l_e|, and its rate is |(L_e + beta_e) Psi|^2 / <Psi, Psi>.  The
same equations give the state after a click of detector e,
Psi <- (L_e + beta_e) Psi = (l_e . psi + beta_e, beta_e psi).  Scaled back to
a first component of 1 this is

    M6h  at arrival i     psi <- psi / (1 + r),   r = l_{e_i} . psi(t_i-) / beta_{e_i}
                          then the jump of M6 / M6c, computed from psi(t_i-) as before

so the click acts first and the jump is the feedback that follows it.  The
factor f = 1 / (1 + r) = beta_e / (beta_e + l_e . psi) is the same for all
modes: a click where the field adds to the reference (r > 0) shrinks the
field, a click where it works against the reference (-1 < r < 0) enlarges
it, a click beyond the cancellation (r < -1) reverses the sign of every mode,
and a click with a weak reference (|r| large) nearly empties the field, as a
click without a reference does.  Untyped arrivals leave the field in place
(their detector is not known).  M2, M3h, M4, M5, M7, M9 and the thinning
bound do not change: they concern the time between arrivals.  f is computed
in the sequential pass with the mark probabilities and, like them, carries no
gradient.  At r = -1 the first component of the state is zero and psi has no
finite value; |1 + r| is floored at BACKACTION_FLOOR (|f| <= 1e6).  The rule
is exact for one emitter.  The gain s (many emitters observed together) is
kept: a click belongs to one emitter, and the state that emitter has after it
is given to all of them, so the stored arrivals s log(1 + |psi|^2) change by
s times what one emitter's click changes.

Sorter tied to the two sides of the book (sorter="sides", added 2026-12-11; off
by default; with the three options above it is the model "mimic5").  The
arrangement of this decoder is one light and K detectors: the field psi is
the light, shared by all types, the frame Q is the sorter that sends it to
the detectors, and the type of an arrival is the detector that clicked.  A
free Q knows nothing about what the K types are.  The vocabulary is two sides
times K/2 (kind, level) pairs: every type (b, k) on the bid has a partner
(a, k) on the ask.  With sorter="sides"

    S1  pairs             type e = (side, k), k = 1 .. K/2, from the names of the vocabulary
    S2  parity            every mode j is even (sigma_j = +1) or odd (sigma_j = -1) under the
                          exchange of the two sides:
                          Q[(b, k), j] = q_kj / sqrt(2),   Q[(a, k), j] = sigma_j q_kj / sqrt(2)
                          with q [K/2, n]; the even columns of q are orthonormal, and so are the odd
                          ones, which makes the columns of Q orthonormal (M1 holds as written)
    S3  one reference     beta_(b, k) = beta_(a, k) = b_k, with b orthogonal to the even columns
        per pair          of q.  sum_e beta_e l_e = 0 then holds mode by mode: for an odd mode the
                          two ports of every pair cancel, for an even mode by the projection
    S4  modes             every memory carries an even and an odd mode, in the channel and in the
                          background: R and P are twice the number of memories given
                          (psi = [Z even | Z odd | B even | B odd], each block ordered by memory)

Nothing else changes: M2, M3h, M4, M5, M6c, M6h, M7 and the samplers read Q
and beta as before.  With x+ and x- the parts of l_e . psi that come from the
even and from the odd modes (x- taken with the sign of the bid), the two rates
of a pair are

    rate_(b, k) = s [ ((b_k + x+ + x-)^2 + b_k^2 |psi|^2) / (1 + |psi|^2) ]
    rate_(a, k) = s [ ((b_k + x+ - x-)^2 + b_k^2 |psi|^2) / (1 + |psi|^2) ]

so their difference is 4 s (b_k + x+) x- / (1 + |psi|^2): a pair is a balanced
homodyne detector that reads the sign of the odd field against b_k + x+, and
their sum does not see that sign.  Changing the sign of every odd mode
exchanges the two rates of every pair.  The frame has (K/2) n free numbers
for n modes where the free sorter has K n: twice the modes of the free sorter
at the same count.  The feedback tables a and c stay free tables [K, .];
they START with the parity of their mode (odd channel modes as the signed
flow, even channel modes as the unsigned flow of the price-moving types,
background columns as random vectors of the mode's parity).

The backbone (S2P2 layers, LayerNorm'd output u, gate) is SS2P2's; it is read
only at arrivals, where it sets the background kick.  The softmin rate head
and the softmax mark head of SS2P2 are not used.

State layout (n extra columns after the backbone's):
    right (packed) : [backbone packed ((2L-1) H) | psi (n)]
    left / query   : [u (H)                      | psi (n)]
old_states forms accepted:  [B, L, H] (field cold-starts at zero),
    [B, L*H + n] (TBPTT / stateful-validation carry), [B, (2L-1)*H + n].

Gaps.  The fastest modes need gaps to better than a microsecond, which the
float32 cumulative timestamps of a window do not give.  Callers that hold the
gaps pass them (gaps=...); a one-event window (the sampler's step) is exact
either way.  `time_quantum` is the clock tick of the data feed: callers snap
OBSERVED gaps to it (snap_gaps) before anything else reads them.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .ss2p2_decoder import SS2P2SetDecoder
from .ss2p2i_decoder import price_direction_signs

DEFAULT_MEMORIES = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
KICK_VAR0 = 0.2          # E[(V g)_p^2] of a freshly initialised kick layer (xavier V, gated g)
DARK_FLOOR = 1e-12
BACKACTION_FLOOR = 1e-6  # floor of |1 + r| in the state after a click (M6h): |f| <= 1e6
SORTERS = ("free", "sides")


def side_pairs(names: Sequence[str]) -> List[Tuple[int, int]]:
    """S1: the (bid, ask) index pairs of a vocabulary whose names carry the
    side as their second field (LO_b_L3 / LO_a_L3, MO_b_L1 / MO_a_L1,
    IS_b_OUT / IS_a_OUT).  Every type must have its partner."""
    index = {str(n): i for i, n in enumerate(names)}
    pairs, seen = [], set()
    for i, name in enumerate(names):
        parts = str(name).split("_")
        if len(parts) < 2 or parts[1] not in ("b", "a"):
            raise ValueError(f"type '{name}' names no side; the sorter 'sides' needs bid / ask pairs")
        if parts[1] != "b":
            continue
        partner = "_".join([parts[0], "a"] + parts[2:])
        if partner not in index:
            raise ValueError(f"type '{name}' has no partner '{partner}' in the vocabulary")
        pairs.append((i, index[partner]))
        seen.update((i, index[partner]))
    if len(seen) != len(names) or 2 * len(pairs) != len(names):
        raise ValueError(f"{len(names)} types do not form bid / ask pairs ({len(pairs)} pairs found)")
    return pairs


def mimic2_mode_layout(memories: Sequence[float], bg_memories: Optional[Sequence[float]] = None,
                       sorter: str = "free"):
    """Memories of the channel modes, memories of the background modes and the
    parity of every mode (channel first), as the decoder lays them out.  The
    free sorter has one mode per memory given and no parity (zeros).  The
    sorter "sides" (S4) has an even and an odd mode per memory: each block is
    [even modes by memory | odd modes by memory]."""
    ch = [float(x) for x in memories]
    bg = [float(x) for x in (bg_memories if bg_memories else memories)]
    if sorter == "sides":
        parity = [1.0] * len(ch) + [-1.0] * len(ch) + [1.0] * len(bg) + [-1.0] * len(bg)
        return ch + ch, bg + bg, parity
    if sorter != "free":
        raise ValueError(f"sorter must be one of {SORTERS}, got '{sorter}'")
    return ch, bg, [0.0] * (len(ch) + len(bg))


def mimic2_init_scales(memories: Sequence[float], bg_memories: Sequence[float], rate: float,
                       signed_fraction: float, branch_channel: float, branch_background: float,
                       fill: float, centred_background: bool = False) -> Dict[str, float]:
    """Starting gain, kick sizes and dark rate.

    In the unsaturated regime one arrival that adds energy |jump|^2 to the
    field triggers s |jump|^2 later arrivals, whatever the memory.  The
    channel starts with branching ratio `branch_channel` (signed types only,
    share rho of arrivals) and the background with `branch_background`, both
    spread evenly over their modes; the dark counts supply the rest of the
    data rate.  The gain s is set so that the arrivals stored in the field at
    those sizes, rate * sum_j share_j * memory_j / 2, are the fraction `fill`
    of s (the field starts well below saturation).

    Background kicks are not centred, so in a mode whose memory holds many
    arrivals they add up in amplitude (about rate * memory of them), not in
    energy.  The starting kick of such a mode is therefore divided by
    sqrt(rate * memory): its standing energy then starts at the size the
    energy count above assumes.  (A starting value only; V is learned.)
    Centred background kicks (centred_background=True) add in energy in every
    mode, so no such division is made for them.
    """
    R, P = len(memories), len(bg_memories)
    m = max(float(rate), 1e-6)
    rho = max(float(signed_fraction), 1e-6)
    coherent = [1.0 if centred_background else max(1.0, m * t) for t in bg_memories]   # arrivals within the memory
    stored = m * (branch_channel / R * sum(memories)
                  + branch_background / P * sum(t / c for t, c in zip(bg_memories, coherent))) / 2.0
    s = max(stored / max(float(fill), 1e-6), 1.0)
    beta0 = math.sqrt(branch_background / (s * P * KICK_VAR0))
    return {"gain": s,
            "alpha": math.sqrt(branch_channel / (rho * s * R)),
            "beta": [beta0 / math.sqrt(c) for c in coherent],
            "dark": m * max(1.0 - branch_channel - branch_background, 0.05) / s}


class Mimic2Decoder(SS2P2SetDecoder):
    is_mimic2 = True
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
        memories: Sequence[float] = DEFAULT_MEMORIES,
        bg_memories: Optional[Sequence[float]] = None,
        branch_channel: float = 0.1,
        branch_background: float = 0.3,
        fill: float = 0.1,
        signed_fraction: float = 0.2,
        type_signs: Optional[Sequence[float]] = None,
        time_quantum: float = 1e-6,
        bg_centre: bool = False,
        reference: bool = False,
        backaction: bool = False,
        sorter: str = "free",
        type_pairs: Optional[Sequence[Sequence[int]]] = None,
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
        # SS2P2's rate head and mark head are replaced by the analysers.
        del self.rate_w, self.raw_scale, self.mark
        if sorter not in SORTERS:
            raise ValueError(f"sorter must be one of {SORTERS}, got '{sorter}'")
        self.sorter = str(sorter)
        # one mode per memory given (free sorter), or an even and an odd one (S4)
        memories, bg_memories, parity = mimic2_mode_layout(memories, bg_memories, self.sorter)
        if min(memories + bg_memories) <= 0:
            raise ValueError("memories must be positive")
        self.R, self.P = len(memories), len(bg_memories)
        self.n = self.R + self.P
        if self.n > self.K:
            raise ValueError(f"{self.n} modes need at least as many event types, vocabulary has {self.K}")
        self.carry_extra_dim = self.n
        self.time_quantum = float(time_quantum or 0.0)
        H = self.recurrent_hidden_size
        self.register_buffer("omega", torch.tensor([1.0 / m for m in memories + bg_memories],
                                                    dtype=torch.float64))
        self.bg_centre = bool(bg_centre)
        self.reference = bool(reference)
        self.backaction = bool(backaction)
        if self.backaction and not self.reference:
            raise ValueError("backaction=True (state after a click, M6h) needs reference=True: "
                             "the rule divides by the reference amplitude of the type that arrived")
        sc = mimic2_init_scales(memories, bg_memories, target_rate, signed_fraction,
                                branch_channel, branch_background, fill,
                                centred_background=self.bg_centre)
        self.init_scales = dict(sc)
        self.register_buffer("alpha", torch.full((self.R,), sc["alpha"]))      # unit of the amplitude table
        self.register_buffer("beta", torch.tensor(sc["beta"], dtype=torch.float32))   # units of the background kick

        if type_signs is None:
            from volume_set_mtpp.training.data_loader import (
                _fixed_bfnx_event_names, LEGACY_EVENT_TYPES, TOTAL_EVENT_TYPES)
            if self.K not in (LEGACY_EVENT_TYPES, TOTAL_EVENT_TYPES):
                raise ValueError(f"type_signs is required for a {self.K}-type vocabulary")
            signs = price_direction_signs(_fixed_bfnx_event_names(self.K))
        else:
            signs = torch.as_tensor(list(type_signs), dtype=torch.float32)
            if signs.numel() != self.K:
                raise ValueError(f"type_signs has {signs.numel()} entries, vocabulary has {self.K}")
        self.register_buffer("type_signs", signs.clone())
        sides = self.sorter == "sides"
        if sides:
            if not self.reference:
                raise ValueError("sorter='sides' needs reference=True: a pair of detectors reads the sign "
                                 "of the odd field against the reference amplitude it shares (S3)")
            self._register_sides(parity, type_pairs, signs)

        # a_{e,r} = s_e alpha_r at init: every channel mode starts as the signed flow at its memory
        amp0 = signs.unsqueeze(1).expand(self.K, self.R).clone()
        if sides:
            # the signed flow is odd under the exchange of the sides: it is the start of the odd
            # channel modes.  The even ones start as the unsigned flow of the price-moving types.
            amp0[:, self.mode_parity[: self.R] > 0] = signs.abs().unsqueeze(1)
        self.amp_raw = nn.Parameter(amp0)
        self.kick = nn.Linear(H, self.P)
        nn.init.xavier_uniform_(self.kick.weight)
        nn.init.zeros_(self.kick.bias)
        if self.bg_centre:
            # c [K, P]: how each type turns the backbone's kick size into a kick (M6c)
            if sides:
                # a random start with the parity of each mode: c_(a, k) = sigma_j c_(b, k)
                half = torch.randn(self.K // 2, self.P)
                self.bg_table = nn.Parameter(half[self.pair_of] * self.port_sign[:, self.R:])
            else:
                self.bg_table = nn.Parameter(torch.randn(self.K, self.P))
        if sides:
            # q [K/2, n] in pair space (S2).  Even columns with zero sum: they start orthogonal to
            # the constant vector, so equal reference amplitudes satisfy S3 at the start.
            frame0 = torch.randn(self.K // 2, self.n)
            even = self.mode_parity > 0
            frame0[:, even] = frame0[:, even] - frame0[:, even].mean(dim=0, keepdim=True)
        else:
            frame0 = torch.randn(self.K, self.n)
            if self.reference:
                # columns with zero sum: Q starts orthogonal to the constant vector, so equal
                # reference amplitudes satisfy sum_e beta_e l_e = 0 at the start
                frame0 = frame0 - frame0.mean(dim=0, keepdim=True)
        self.frame_raw = nn.Parameter(frame0)                                  # Q = its orthonormal factor
        self.log_gain = nn.Parameter(torch.tensor(math.log(sc["gain"])))
        if self.reference:
            # beta = ref_unit * (ref_raw minus its part along the columns of Q).  ref_raw = 1 at the
            # start, so beta_e = sqrt(d / K): the reference alone gives the starting dark rate (M3h).
            # The unit keeps the parameter of order one, as alpha does for the amplitude table: an
            # optimiser step of the size of the learning rate is then a small relative change of beta
            # (with beta itself as the parameter, about 0.02, a step of 2e-3 was 10% of it).
            self.register_buffer("ref_unit", torch.tensor(math.sqrt(sc["dark"] / self.K)))
            # one free number per type, or per bid / ask pair with the sorter "sides" (S3)
            self.ref_raw = nn.Parameter(torch.ones(self.K // 2 if sides else self.K))
        else:
            self.log_dark = nn.Parameter(torch.full((self.K,), math.log(sc["dark"] / self.K)))
        self.collect_stats = False
        self._stats: Dict[str, torch.Tensor] = {}

    def _register_sides(self, parity: Sequence[float], type_pairs, signs: torch.Tensor) -> None:
        """Index tables of the sorter "sides" (S1, S2): the pair of every type,
        the parity of every mode, and the sign with which each detector reads
        each mode (bid +1; ask the parity of the mode)."""
        K, n = self.K, self.n
        if type_pairs is None:
            from volume_set_mtpp.training.data_loader import (
                _fixed_bfnx_event_names, LEGACY_EVENT_TYPES, TOTAL_EVENT_TYPES)
            if K not in (LEGACY_EVENT_TYPES, TOTAL_EVENT_TYPES):
                raise ValueError(f"type_pairs is required for a {K}-type vocabulary")
            type_pairs = side_pairs(_fixed_bfnx_event_names(K))
        pairs = torch.as_tensor([[int(b), int(a)] for b, a in type_pairs], dtype=torch.long)
        if K % 2 or tuple(pairs.shape) != (K // 2, 2) or sorted(pairs.flatten().tolist()) != list(range(K)):
            raise ValueError(f"type_pairs must split the {K} types into {K // 2} (bid, ask) pairs")
        if not torch.equal(signs[pairs[:, 0]], -signs[pairs[:, 1]]):
            raise ValueError("the price-direction signs of a bid / ask pair must be opposite")
        par = torch.tensor([float(x) for x in parity], dtype=torch.float32)
        even = (par > 0).nonzero(as_tuple=True)[0]
        odd = (par < 0).nonzero(as_tuple=True)[0]
        if even.numel() + odd.numel() != n:
            raise ValueError("every mode of the sorter 'sides' must be even or odd")
        if even.numel() > K // 2 - 1 or odd.numel() > K // 2:
            raise ValueError(f"{even.numel()} even and {odd.numel()} odd modes do not fit {K // 2} pairs "
                             f"(at most {K // 2 - 1} even, so that a reference is left, and {K // 2} odd)")
        pair_of = torch.empty(K, dtype=torch.long)
        pair_of[pairs[:, 0]] = torch.arange(K // 2)
        pair_of[pairs[:, 1]] = torch.arange(K // 2)
        port_sign = torch.ones(K, n)
        port_sign[pairs[:, 1]] = par.unsqueeze(0)
        unsort = torch.empty(n, dtype=torch.long)
        unsort[torch.cat([even, odd])] = torch.arange(n)
        self.register_buffer("mode_parity", par)            # [n]: +1 even, -1 odd
        self.register_buffer("pair_bid", pairs[:, 0].clone())
        self.register_buffer("pair_ask", pairs[:, 1].clone())
        self.register_buffer("pair_of", pair_of)            # [K]: the pair of each type
        self.register_buffer("port_sign", port_sign)        # [K, n]
        self.register_buffer("even_modes", even)
        self.register_buffer("odd_modes", odd)
        self.register_buffer("mode_unsort", unsort)         # [even | odd] columns -> mode order

    # ------------------------------------------------------------- parameters
    @staticmethod
    def _wide(device) -> torch.dtype:
        return torch.float32 if device.type == "mps" else torch.float64

    def gain(self) -> torch.Tensor:
        return torch.exp(self.log_gain)

    def dark(self) -> torch.Tensor:
        """d_e, [K].  With a reference amplitude the dark counts are the counts
        of the reference alone, d_e = beta_e^2 (M3h)."""
        if self.reference:
            b = self.reference_amplitudes()
            return b * b + DARK_FLOOR
        return torch.exp(self.log_dark) + DARK_FLOOR

    def amplitudes(self) -> torch.Tensor:
        """A^T, [K, R]: row e is the amplitude vector a_e."""
        return self.amp_raw * self.alpha.to(self.amp_raw.dtype)

    def _pair_frame(self) -> torch.Tensor:
        """q, [K/2, n] (S2, wide precision): the frame in pair space.  Its even
        columns are orthonormal and so are its odd columns (two factorisations)."""
        raw = self.frame_raw.to(self._wide(self.frame_raw.device))
        qe = torch.linalg.qr(raw[:, self.even_modes], mode="reduced")[0]
        qo = torch.linalg.qr(raw[:, self.odd_modes], mode="reduced")[0]
        return torch.cat([qe, qo], dim=1)[:, self.mode_unsort]

    def frame(self) -> torch.Tensor:
        """Q, [K, n], orthonormal columns.  With a reference amplitude the
        factorisation runs in wide precision (see reference_amplitudes).
        With the sorter "sides" the two detectors of a pair read a mode with
        the same weight, and with the opposite sign if the mode is odd (S2)."""
        if self.sorter == "sides":
            q = self._pair_frame()
            return q[self.pair_of] * self.port_sign.to(q.dtype) * math.sqrt(0.5)
        if self.reference:
            return torch.linalg.qr(self.frame_raw.to(self._wide(self.frame_raw.device)), mode="reduced")[0]
        return torch.linalg.qr(self.frame_raw, mode="reduced")[0]

    def _reference_now(self) -> torch.Tensor:
        """beta from the parameters as they are (no cache)."""
        if self.sorter == "sides":
            # S3: one amplitude per pair, the part of ref_raw orthogonal to the even columns of
            # q; the odd modes cancel between the two detectors of every pair
            qe = self._pair_frame()[:, self.even_modes]
            r = self.ref_raw.to(qe.dtype) * self.ref_unit.to(qe.dtype)
            return (r - qe @ (qe.t() @ r))[self.pair_of]
        q = self.frame()
        r = self.ref_raw.to(q.dtype) * self.ref_unit.to(q.dtype)
        return r - q @ (q.t() @ r)

    def reference_amplitudes(self) -> torch.Tensor:
        """beta, [K] (M3h): the part of the free vector ref_raw orthogonal to
        the columns of Q, so sum_e beta_e l_e = sqrt(gamma) * (Q^T beta) = 0 by
        construction.  Wide precision: the fastest analysers carry
        sqrt(gamma) of order 1e3, and what is left of Q^T beta is multiplied
        by it in the sum of the type rates.  Cached like the analysers.
        With the sorter "sides" the two types of a pair share one amplitude (S3)."""
        if not self.reference:
            raise RuntimeError("this mimic2 decoder has no reference amplitude (reference=False)")
        if torch.is_grad_enabled() and (self.frame_raw.requires_grad or self.ref_raw.requires_grad):
            return self._reference_now()
        key = (self.frame_raw._version, self.ref_raw._version, self.frame_raw.device, self.frame_raw.dtype)
        if getattr(self, "_reference_key", None) != key:
            self._reference_cached = self._reference_now().detach()
            self._reference_key = key
        return self._reference_cached

    @staticmethod
    def _click_factor(amp_own: torch.Tensor, ref_own: torch.Tensor) -> torch.Tensor:
        """f = beta_e / (beta_e + l_e . psi) = 1 / (1 + r)  (M6h), with
        |beta_e + l_e . psi| floored at BACKACTION_FLOOR |beta_e| (and at the
        smallest normal number, so that an empty field with beta_e = 0 gives
        f = 0 and stays empty)."""
        den = ref_own + amp_own
        lim = BACKACTION_FLOOR * ref_own.abs() + torch.finfo(den.dtype).tiny
        den = torch.where(den.abs() < lim, torch.where(den < 0, -lim, lim), den)
        return ref_own / den

    @torch.no_grad()
    def click_factors(self, psi: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        """f of M6h for fields psi [..., n] at their left limits and the types
        [...] that arrive there -> [...] (wide).  All ones without the rule."""
        w = self._wide(psi.device)
        if not self.backaction:
            return torch.ones(psi.shape[:-1], device=psi.device, dtype=w)
        L = self.analysers().to(w)
        b = self.reference_amplitudes().to(w)
        amp_own = (psi.to(w) * L[types]).sum(dim=-1)
        return self._click_factor(amp_own, b[types])

    def analysers(self) -> torch.Tensor:
        """L, [K, n]: row e is l_e = Q[e, :] sqrt(gamma), so L^T L = diag(gamma).
        Without gradients (evaluation, sampling) the factorisation is cached
        until the parameter changes."""
        if torch.is_grad_enabled() and self.frame_raw.requires_grad:
            q = self.frame()
            return q * torch.sqrt(2.0 * self.omega).to(q.dtype)
        key = (self.frame_raw._version, self.frame_raw.device, self.frame_raw.dtype)
        if getattr(self, "_analysers_key", None) != key:
            q = self.frame().detach()
            self._analysers_cached = q * torch.sqrt(2.0 * self.omega).to(q.dtype)
            self._analysers_key = key
        return self._analysers_cached

    def snap_gaps(self, gaps: torch.Tensor) -> torch.Tensor:
        """Observed gaps rounded to the feed's clock tick (no-op when time_quantum = 0)."""
        if self.time_quantum <= 0:
            return gaps
        return torch.round(gaps / self.time_quantum) * self.time_quantum

    # ------------------------------------------------------------- heads
    def _split(self, h: torch.Tensor):
        H = self.recurrent_hidden_size
        if h.shape[-1] != H + self.n:
            raise ValueError(f"head input has width {h.shape[-1]}, expected {H + self.n} ([u | psi]); "
                             f"was the state built by another decoder?")
        return h[..., :H], h[..., H:]

    def field_type_rates(self, psi: torch.Tensor, analysers: Optional[torch.Tensor] = None) -> torch.Tensor:
        """rate_e / s for a field psi [..., n] -> [..., K]  (M3, or M3h with a
        reference amplitude, without the gain).
        Computed in wide precision whatever the input (float32 matrix products
        may run in TF32 on a GPU, three significant digits), returned in the
        input's dtype."""
        w = self._wide(psi.device)
        L = (self.analysers() if analysers is None else analysers).to(w)
        f = psi.to(w)
        amp = f @ L.t()
        energy = (f * f).sum(dim=-1, keepdim=True)
        norm1 = 1.0 + energy
        if self.reference:
            # ((l.psi)^2 + 2 beta l.psi) / (1 + |psi|^2) + beta^2, written as a sum of squares
            b = self.reference_amplitudes().to(w)
            return (((amp + b) ** 2 + b * b * energy) / norm1 + DARK_FLOOR).to(psi.dtype)
        return (amp * amp / norm1 + self.dark().to(w)).to(psi.dtype)

    def field_rate(self, psi: torch.Tensor) -> torch.Tensor:
        """lambda for a field psi [..., n] -> [...]  (M4)."""
        w = self._wide(psi.device)
        gamma = (2.0 * self.omega).to(w)
        p2 = psi.to(w) ** 2
        rel = (p2 * gamma).sum(dim=-1) / (1.0 + p2.sum(dim=-1)) + self.dark().sum().to(w)
        return (self.gain().to(w) * rel).to(psi.dtype)

    def ground_intensity(self, h: torch.Tensor) -> torch.Tensor:
        return self.field_rate(self._split(h)[1])

    def mark_score(self, h: torch.Tensor, state_features=None) -> torch.Tensor:
        """log(rate_e / s): softmax of it is p(e | t) = rate_e / lambda (M5)."""
        return torch.log(self.field_type_rates(self._split(h)[1]))

    def rate_bounds(self):
        """(floor, ceiling) of lambda: s d and s (gamma_max + d)."""
        s, d = float(self.gain()), float(self.dark().sum())
        return s * d, s * (2.0 * float(self.omega.max()) + d)

    # ------------------------------------------------------------- field dynamics
    def _decay_field(self, psi: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """M2: psi [..., n] after elapsed time dt [...] (wide precision)."""
        w = self._wide(psi.device)
        om = self.omega.to(device=psi.device, dtype=w)
        return psi.to(w) * torch.exp(-(dt.to(w).clamp(min=0.0).unsqueeze(-1) * om))

    def closed_gap_compensators(self, right_states: torch.Tensor, gaps: torch.Tensor,
                                scale: float = 1.0) -> torch.Tensor:
        """M7: int_0^gap lambda du in closed form.  right_states [..., D] packed
        right states (or just the field, [..., n]); gaps [...] >= 0.  Returns [...]."""
        w = self._wide(gaps.device)
        psi0 = right_states[..., -self.n:].to(w)
        g = gaps.to(w).clamp(min=0.0)
        gamma = 2.0 * self.omega.to(device=g.device, dtype=w)
        p2 = psi0 * psi0
        lost = (p2 * (-torch.expm1(-(g.unsqueeze(-1) * gamma)))).sum(dim=-1)   # energy released in the gap
        norm0 = 1.0 + p2.sum(dim=-1)
        out = self.gain().to(w) * float(scale) * (-torch.log1p(-lost / norm0) + self.dark().sum().to(w) * g)
        return out.to(gaps.dtype)

    def invert_compensator(self, psi0: torch.Tensor, target: torch.Tensor, scale: float = 1.0,
                           iters: int = 80) -> torch.Tensor:
        """M10: the elapsed time u with scale * (M7 over [0, u]) = target, by
        bisection on [0, target / (scale s d)] (M7 is increasing in u and at
        least scale s d u).  psi0 [m, n], target [m] > 0 -> u [m] (wide)."""
        w = self._wide(psi0.device)
        tgt = target.to(w)
        lo = torch.zeros_like(tgt)
        hi = tgt / (float(scale) * self.gain().to(w) * self.dark().sum().to(w))
        for _ in range(int(iters)):
            mid = 0.5 * (lo + hi)
            below = self.closed_gap_compensators(psi0, mid, scale=scale).to(w) < tgt
            lo = torch.where(below, mid, lo)
            hi = torch.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def _kicks(self, u_right: torch.Tensor) -> torch.Tensor:
        """Background kick V g(t_i+) from the backbone output just after an arrival."""
        g = torch.sigmoid(self.gate(u_right)) * torch.tanh(u_right)
        return self.kick(g) * self.beta.to(u_right.dtype)

    @torch.no_grad()
    def _mark_probs(self, a1, kicks, types, typed, psi0, L, dark, A, C=None, ref=None):
        """p(e | t_i) at every arrival of a window, [B, N, K].

        The centred jump of arrival i needs p at its left limit, which depends
        on the field and therefore on every earlier jump: a sequential pass.
        It runs without gradients (p is detached in M6); the field itself is
        then rebuilt by the parallel scan with these probabilities fixed.
        With a table C [K, P] the background kick is the centred one (M6c):
        `kicks` then holds the kick sizes V g(t_i-).
        With reference amplitudes ref [K] the type rates are M3h (`dark` is
        then not used: the dark counts are ref^2).
        Returns (p, f): f [B, N] is the factor of M6h by which the click of
        arrival i rescales the field before the jump is added (None without
        the rule; 1 at untyped arrivals).
        """
        B, N, _ = a1.shape
        R = self.R
        cpu = torch.device("cpu")
        a1, kicks, psi = a1.to(cpu), kicks.to(cpu, a1.dtype), psi0.to(cpu, a1.dtype).clone()
        Lt, dark, A = L.to(cpu, a1.dtype).t().contiguous(), dark.to(cpu, a1.dtype), A.to(cpu, a1.dtype)
        types, typed = types.to(cpu), typed.to(cpu, a1.dtype)
        if C is not None:
            C = C.to(cpu, a1.dtype)
        if ref is not None:
            ref = ref.to(cpu, a1.dtype)
            ref2 = ref * ref
        out = torch.empty(B, N, self.K, dtype=a1.dtype)
        back = self.backaction and ref is not None
        fac = torch.ones(B, N, dtype=a1.dtype) if back else None
        for i in range(N):
            psi = psi * a1[:, i]
            amp = psi @ Lt
            energy = (psi * psi).sum(dim=-1, keepdim=True)
            if ref is None:
                rel = amp * amp / (1.0 + energy) + dark
            else:
                rel = ((amp + ref) ** 2 + ref2 * energy) / (1.0 + energy) + DARK_FLOOR
            p = rel / rel.sum(dim=-1, keepdim=True)
            out[:, i] = p
            if back:
                # M6h: the click of detector e_i, Psi <- (L_e + beta_e) Psi, before the jump
                e = types[:, i:i + 1]
                f = self._click_factor(amp.gather(1, e).squeeze(1), ref[types[:, i]])
                f = torch.where(typed[:, i] > 0, f, torch.ones_like(f))
                fac[:, i] = f
                psi = psi * f.unsqueeze(-1)
            psi[:, :R] += (A[types[:, i]] - p @ A) * typed[:, i:i + 1]
            if C is None:
                psi[:, R:] += kicks[:, i]
            else:
                psi[:, R:] += (C[types[:, i]] - p @ C) * kicks[:, i] * typed[:, i:i + 1]
        return out, fac

    def _field_scan(self, marks, dt, kicks, psi0):
        """Left / right limits of psi over a window.  dt [B, N] (wide), kicks
        [B, N, P].  Returns right [B, N+1, n] (index 0 = carried field) and
        left [B, N, n], in wide precision."""
        B, N = dt.shape
        w = dt.dtype
        om = self.omega.to(device=dt.device, dtype=w)
        a1 = torch.exp(-(dt.unsqueeze(-1) * om))                                   # [B, N, n]
        mf = marks.float()
        typed = (mf.sum(dim=-1) > 0).to(w)                                          # [B, N]
        types = mf.argmax(dim=-1)                                                   # scored type
        A = self.amplitudes().to(w)                                                 # [K, R]
        L = self.analysers().to(w)
        kicks = kicks.to(w)
        psi0w = dt.new_zeros(B, self.n) if psi0 is None else psi0.to(w)
        C = self.bg_table.to(w) if self.bg_centre else None                        # [K, P]
        ref = self.reference_amplitudes().detach() if self.reference else None    # M3h
        p, fac = self._mark_probs(a1.detach(), kicks.detach(), types, typed, psi0w.detach(),
                                  L.detach(), self.dark().detach(), A.detach(),
                                  C=None if C is None else C.detach(), ref=ref)
        p = p.to(device=dt.device, dtype=w)
        J = (A[types] - p @ A) * typed.unsqueeze(-1)                                # [B, N, R]
        if C is not None:
            kicks = (C[types] - p @ C) * kicks * typed.unsqueeze(-1)                # M6c, [B, N, P]
        jump = torch.cat([J, kicks], dim=-1)                                        # [B, N, n]
        jump_prev = torch.cat([jump.new_zeros(B, 1, self.n), jump[:, :-1]], dim=1)
        if fac is None:
            left = self._scan_doubling(psi0w, a1, a1 * jump_prev)                   # [B, N, n]
            mid = left
        else:
            # M6h: right_i = f_i left_i + jump_i, so left_i = a_i (f_{i-1} left_{i-1} + jump_{i-1}).
            # f is fixed (no gradient), which keeps the recursion linear in the jumps.
            fac = fac.to(device=dt.device, dtype=w).unsqueeze(-1)                   # [B, N, 1]
            fac_prev = torch.cat([fac.new_ones(B, 1, 1), fac[:, :-1]], dim=1)
            left = self._scan_doubling(psi0w, a1 * fac_prev, a1 * jump_prev)        # [B, N, n]
            mid = left * fac                                                        # field after the click
        right = torch.cat([psi0w.unsqueeze(1), mid + jump], dim=1)                  # [B, N+1, n]
        if self.collect_stats:
            self._accumulate_stats(dt, left.detach(), right.detach(), J.detach(), kicks.detach(), typed,
                                   mid=mid.detach(), fac=None if fac is None else fac.squeeze(-1))
        return right, left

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
                raise ValueError(f"mimic2 old_states shape {tuple(old_states.shape)} unrecognized")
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
        # backbone output just after each arrival (elapsed time 0 from its right state)
        u_right = SS2P2SetDecoder.hidden_from_right(
            self, right_b[:, 1:], right_b.new_zeros(B, N, 1))[:, :, 0]              # [B, N, H]
        if self.bg_centre:
            # kick size from the backbone output at the left limit of each arrival
            right_f, left_f = self._field_scan(marks, dt, self._kicks(left_b), psi0)
        else:
            right_f, left_f = self._field_scan(marks, dt, self._kicks(u_right), psi0)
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
        """psi at offsets dts [B, M, Q] after right states [B, M, D] -> [B, M, Q, n] (wide).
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
    def _accumulate_stats(self, dt, left, right, J, kicks, typed, mid=None, fac=None) -> None:
        """mid: the field after the click and before the jump (M6h; the left
        limit without the rule), fac [B, N] the factor of the click."""
        R = self.R
        gamma = 2.0 * self.omega.to(device=dt.device, dtype=dt.dtype)
        r0 = right[:, :-1]                                             # field each gap starts from
        e0 = r0 * r0
        lost = e0 * (-torch.expm1(-(dt.unsqueeze(-1) * gamma)))        # energy released per mode
        n0 = 1.0 + e0.sum(dim=-1)
        l2 = (left * left).sum(dim=-1)
        r2 = (right[:, 1:] ** 2).sum(dim=-1)
        if mid is None:
            mid = left
        if fac is not None:
            m2 = (mid * mid).sum(dim=-1)
            tf = fac[typed > 0]
            self._add({
                "stored_click": (torch.log1p(m2) - torch.log1p(l2)).sum(),       # / s, the click alone
                "click_energy": (mid * mid - left * left).sum(dim=(0, 1)),       # [n]
                "click_flips": (tf < 0).to(dt.dtype).sum(),
                "click_small": (tf.abs() < 0.5).to(dt.dtype).sum(),
                "click_large": (tf.abs() > 2.0).to(dt.dtype).sum(),
                "click_log_abs": torch.log(tf.abs().clamp_min(1e-300)).sum(),
                # interference of the jump with the field after the click.  It need not vanish
                # on average for a centred jump: f and the jump both depend on the type drawn.
                "cross_z_click": (2.0 * mid[..., :R] * J).sum(dim=(0, 1)),       # [R]
                "cross_b_click": (2.0 * mid[..., R:] * kicks).sum(dim=(0, 1)),   # [P]
            })
        # energy_in is what the JUMP adds (right^2 - mid^2); what the click itself changes is
        # click_energy.  cross_z / cross_b keep the left limit: 2 psi(t-) . jump has mean zero
        # for a centred jump with or without the click, so cross / self stays the centring check.
        # Without the rule mid is the left limit and nothing changes.
        self._add({
            "time": dt.sum(),
            "n_arrivals": torch.tensor(float(dt.numel()), device=dt.device, dtype=dt.dtype),
            "n_typed": typed.sum(),
            "field_comp": (-torch.log1p(-lost.sum(dim=-1) / n0)).sum(),         # / s
            "stored_added": (torch.log1p(r2) - torch.log1p(l2)).sum(),          # / s, click and jump
            "energy_out": lost.sum(dim=(0, 1)),                                  # [n]
            "energy_in": (right[:, 1:] ** 2 - mid ** 2).sum(dim=(0, 1)),         # [n]
            "left_energy": (left * left).sum(dim=(0, 1)),                        # [n]
            "inv_norm": (1.0 / (1.0 + l2)).sum(),
            "self_z": (J * J).sum(dim=(0, 1)),                                   # [R]
            "cross_z": (2.0 * left[..., :R] * J).sum(dim=(0, 1)),                # [R]
            "self_b": (kicks * kicks).sum(dim=(0, 1)),                           # [P]
            "cross_b": (2.0 * left[..., R:] * kicks).sum(dim=(0, 1)),            # [P]
        })

    @torch.no_grad()
    def accumulate_head_stats(self, h_left: torch.Tensor) -> None:
        """Share of the dark counts in the rate at event left limits."""
        psi = self._split(h_left)[1].double()
        lam = self.field_rate(psi)
        dark_rate = float(self.gain()) * float(self.dark().sum())
        self._add({"sum_dark_share": (dark_rate / lam).sum(),
                   "sum_log_rate": torch.log(lam).sum(),
                   "n_left": torch.tensor(float(lam.numel()), device=lam.device, dtype=torch.float64)})

    @torch.no_grad()
    def stats_summary(self) -> Dict[str, object]:
        """Field diagnostics from the accumulated statistics.

        n_branch: mean number of stored arrivals one arrival adds, s times the
        mean rise of log(1 + |psi|^2); with the dark rate s d it gives the
        stationary rate s d / (1 - n_branch).  field_share: share of the
        compensator that the field supplies (the rest is dark counts).
        energy_out_share: share of the released energy per mode.  cross / self:
        for the energy an arrival adds to a mode, the term 2 psi . jump over
        |jump|^2 (interference with the standing field over the jump's own).
        The standing field of that term is the left limit, so the ratio is
        near zero for centred jumps with or without the click rule M6h.  With
        the rule, *_cross_after_click_over_self is the same ratio against the
        field after the click (what the jump's energy really interferes with;
        not zero on average, the factor and the jump both depend on the
        type), and n_branch splits into the stored arrivals the click itself
        changes (n_branch_click, the factor f applied to the field) and those
        the jump adds (n_branch_jump).  click_*: shares of typed arrivals
        whose f is negative (every mode changes sign), below 0.5 and above 2
        in size, and the mean of log |f|.
        """
        s = self._stats
        if not s or float(s.get("n_arrivals", 0.0)) <= 0:
            return {}
        gain, d = float(self.gain()), float(self.dark().sum())
        n_arr, T = float(s["n_arrivals"]), float(s["time"])
        n_branch = gain * float(s["stored_added"]) / n_arr
        field = gain * float(s["field_comp"])
        out_e = s["energy_out"]
        ratio = lambda a, b: [float(x) / float(y) if float(y) > 0 else float("nan") for x, y in zip(a, b)]
        out = {
            "gain": gain, "dark_rate": gain * d, "ceiling": self.rate_bounds()[1],
            "reference_amplitude": bool(self.reference),      # True: dark_rate is the reference's rate s |beta|^2
            "memories": [1.0 / float(o) for o in self.omega],
            "channel_modes": self.R, "background_modes": self.P,
            "data_rate": n_arr / T if T > 0 else float("nan"),
            "n_branch": n_branch,
            "stationary_rate": gain * d / (1.0 - n_branch) if n_branch < 1 else float("inf"),
            "field_share": field / (field + gain * d * T) if T > 0 else float("nan"),
            "energy_out_share": (out_e / out_e.sum().clamp_min(1e-300)).tolist(),
            "mean_left_energy": (s["left_energy"] / n_arr).tolist(),
            "mean_inv_norm": float(s["inv_norm"]) / n_arr,
            "channel_cross_over_self": ratio(s["cross_z"], s["self_z"]),
            "background_cross_over_self": ratio(s["cross_b"], s["self_b"]),
            "channel_energy_in_share": float(s["energy_in"][: self.R].sum() / s["energy_in"].sum()),
            "typed_fraction": float(s["n_typed"]) / n_arr,
            "amp_signed_mean": [float((self.amp_raw[:, r] * self.type_signs).sum()
                                      / self.type_signs.abs().sum().clamp_min(1.0)) for r in range(self.R)],
        }
        out["click_rule"] = bool(self.backaction)          # True: state after a click is (L_e + beta_e) Psi (M6h)
        out["sorter"] = self.sorter                        # "sides": every mode even or odd under bid <-> ask (S2)
        if self.sorter == "sides":
            out["mode_parity"] = [int(x) for x in self.mode_parity.tolist()]      # +1 even, -1 odd, per mode
            odd = self.mode_parity < 0
            out["odd_energy_out_share"] = float(out_e[odd.to(out_e.device)].sum() / out_e.sum().clamp_min(1e-300))
        if "stored_click" in s:
            n_typed = max(float(s["n_typed"]), 1.0)
            n_click = gain * float(s["stored_click"]) / n_arr
            out.update({
                "n_branch_click": n_click, "n_branch_jump": n_branch - n_click,
                "click_energy_per_arrival": (s["click_energy"] / n_arr).tolist(),
                "click_flip_share": float(s["click_flips"]) / n_typed,
                "click_small_share": float(s["click_small"]) / n_typed,
                "click_large_share": float(s["click_large"]) / n_typed,
                "click_mean_log_abs_factor": float(s["click_log_abs"]) / n_typed,
                "channel_cross_after_click_over_self": ratio(s["cross_z_click"], s["self_z"]),
                "background_cross_after_click_over_self": ratio(s["cross_b_click"], s["self_b"]),
            })
        if "n_left" in s and float(s["n_left"]) > 0:
            out["dark_share_at_events"] = float(s["sum_dark_share"] / s["n_left"])
        unsigned = self.type_signs == 0
        if bool(unsigned.any()):
            out["amp_unsigned_rms"] = self.amp_raw[unsigned].pow(2).mean(dim=0).sqrt().tolist()
        return out
