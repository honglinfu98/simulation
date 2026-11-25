"""SS2P2 with an interference channel (method draft, Sections 3.4-3.10).

    SS2P2  : z_raw(t) = w^T g_t + b
    here   : z_raw(t) = w^T g_t + b + q_t

The backbone, the bounded rate head and the rate-neutral mark head are SS2P2's,
verbatim (subclass).  The new part is a small signed linear state

    Z_r(t) = sum_{t_i < t} J_{i,r} exp(-omega_r (t - t_i)),      r = 1..R
    J_i    = a_{e_i} - abar(t_i),   abar(t) = sum_e p(e | t) a_e

with a learned amplitude table A = [a_1 .. a_K] in R^{R x K}, fixed decay rates
omega_r, and jumps centered by the mark head's own prediction (probabilities
detached, so the timing terms never train the mark head).  The rate reads

    mode "full":  q_t = ||Z_t||^2 = D_t + I_t      (self terms + cross terms)
    mode "self":  q_t = sum_r D_r(t)               (the twin of Section 3.10)

where D_r decays at 2 omega_r and jumps by J_{i,r}^2.  Both states are always
tracked, so one checkpoint can be read either way and the cross/self split can
be measured on real data.

State layout (E = 2R extra columns after the backbone's):
    right (packed) : [backbone packed ((2L-1) H) | Z (R) | D (R)]
    left / query   : [u (H)                      | Z (R) | D (R)]
old_states forms accepted by get_states_and_event_left_states:
    [B, L, H]             layer states only (channel cold-starts at zero)
    [B, L*H + E]          TBPTT / stateful-validation carry
    [B, (2L-1)*H + E]     full packed right state (evaluation / rollout carry)

Guarantees: z = c - softplus(c - z_raw) < c for every z_raw, so the ceiling
lambda < varsigma * softplus(c) holds whatever q is (rate_bounds is inherited
and stays an exact thinning bound).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ss2p2_decoder import SS2P2SetDecoder

LN2 = math.log(2.0)


def price_direction_signs(names: Sequence[str]) -> torch.Tensor:
    """s_e in {-1, 0, +1}: the direction in which event type e moves the price.

    +1: market order consuming the ask (MO_a), inside-spread order on the bid
    (IS_b_*).  -1: market order consuming the bid (MO_b), inside-spread order
    on the ask (IS_a_*).  0: limit and cancel orders.
    """
    s = torch.zeros(len(names))
    for i, name in enumerate(names):
        parts = str(name).split("_")
        if len(parts) < 2:
            continue
        kind, side = parts[0], parts[1]
        if kind == "MO":
            s[i] = 1.0 if side == "a" else -1.0
        elif kind == "IS":
            s[i] = 1.0 if side == "b" else -1.0
    return s


def init_amplitude_scale(memories: Sequence[float], q0: float, signed_fraction: float,
                         rate: float) -> torch.Tensor:
    """Eq. (12): alpha_r = sqrt(2 omega_r q0 / (R rho m)), so that E[q] ~ q0 at init."""
    R = len(memories)
    omega = torch.tensor([1.0 / float(m) for m in memories], dtype=torch.float64)
    rho = max(float(signed_fraction), 1e-6)
    m = max(float(rate), 1e-6)
    return torch.sqrt(2.0 * omega * float(q0) / (R * rho * m)).float()


class SS2P2InterferenceDecoder(SS2P2SetDecoder):
    is_intf = True
    # Quadrature nodes, thinning proposals and event-time left limits must be
    # the same function of the state: drive upper layers with the fresh lower
    # output on the query path too (see S2P2SetDecoder._query_from_packed).
    consistent_query_path = True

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
        wnorm_cap: float = 14.0,
        mark_hidden: Optional[int] = None,
        use_scan: bool = False,
        memories: Sequence[float] = (2.0, 20.0, 200.0),
        q0: float = 0.06,
        signed_fraction: float = 0.2,
        mode: str = "full",
        type_signs: Optional[Sequence[float]] = None,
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
            wnorm_cap=wnorm_cap,
            mark_hidden=mark_hidden,
            use_scan=use_scan,
        )
        if mode not in ("full", "self", "off"):
            raise ValueError(f"mode must be 'full', 'self' or 'off', got {mode!r}")
        self.mode = mode
        self.R = len(memories)
        self.carry_extra_dim = 2 * self.R
        self.q0 = float(q0)
        self.register_buffer("omega", torch.tensor([1.0 / float(m) for m in memories]))
        # Amplitudes are learned in units of alpha_r: a_{e,r} = alpha_r * amp_raw[e, r].
        # Raw entries are O(1) for every channel, so one Adam step moves every
        # channel by the same relative amount (alpha spans a decade across r,
        # and q is quadratic in the amplitudes).
        self.register_buffer("alpha", init_amplitude_scale(memories, q0, signed_fraction, target_rate))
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
        # a_{e,r} = s_e alpha_r at init (row signs fixed here: the model is
        # invariant to flipping a whole row, the init picks the representative).
        self.amp_raw = nn.Parameter(signs.unsqueeze(1).expand(self.K, self.R).clone())
        self.collect_stats = False
        self._stats: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- amplitudes
    def amplitudes(self) -> torch.Tensor:
        """A^T, shape [K, R]: row e is the amplitude vector a_e."""
        return self.amp_raw * self.alpha.to(self.amp_raw.dtype)

    @torch.no_grad()
    def interference_matrix(self) -> torch.Tensor:
        """K = A^T A, [K, K]: K[e, e'] = a_e . a_e'."""
        A = self.amplitudes()
        return A @ A.t()

    # ------------------------------------------------------------- heads
    def _split(self, h: torch.Tensor):
        H, R = self.recurrent_hidden_size, self.R
        if h.shape[-1] != H + 2 * R:
            raise ValueError(f"head input has width {h.shape[-1]}, expected {H + 2 * R} "
                             f"([u | Z | D]); was the state built by another decoder?")
        return h[..., :H], h[..., H:H + R], h[..., H + R:]

    def channel_term(self, h: torch.Tensor) -> torch.Tensor:
        """q_t entering the pre-activation: ||Z||^2 (full), sum_r D_r (self), 0 (off)."""
        _, Z, D = self._split(h)
        if self.mode == "full":
            return (Z * Z).sum(dim=-1)
        if self.mode == "self":
            return D.sum(dim=-1)
        return torch.zeros_like(Z[..., 0])

    def _pre_activation(self, h: torch.Tensor) -> torch.Tensor:
        u, _, _ = self._split(h)
        o = torch.sigmoid(self.gate(u))
        g = o * torch.tanh(u)
        return self.rate_w(g).squeeze(-1) + self.channel_term(h)

    def ground_intensity(self, h: torch.Tensor) -> torch.Tensor:
        """lambda = varsigma * softplus(c - softplus(c - z_raw)), z_raw = w^T g + b + q."""
        z_raw = self._pre_activation(h)
        c = self.wnorm_cap
        z = c - F.softplus(c - z_raw)
        return F.softplus(self.raw_scale) * F.softplus(z)

    def mark_score(self, h: torch.Tensor, state_features=None) -> torch.Tensor:
        return self.mark(h[..., : self.recurrent_hidden_size])

    # ------------------------------------------------------------- channel state
    def _jumps(self, marks: torch.Tensor, u_left: torch.Tensor) -> torch.Tensor:
        """Centered jumps J_i = a_{e_i} - abar(t_i), [B, N, R]; zero for untyped arrivals.

        e_i is the scored type (first active type in vocabulary order, the
        same argmax the mark likelihood uses).  abar uses the mark head's
        left-limit distribution with gradients stopped: A is trained through
        both terms, the mark head through neither.
        """
        A = self.amplitudes()                                         # [K, R]
        mf = marks.float()
        typed = (mf.sum(dim=-1, keepdim=True) > 0).to(A.dtype)        # [B, N, 1]
        a_e = A[mf.argmax(dim=-1)]                                    # [B, N, R]
        with torch.no_grad():
            p = torch.softmax(self.mark(u_left), dim=-1)              # [B, N, K]
        abar = p.to(A.dtype) @ A                                      # [B, N, R]
        return (a_e - abar) * typed

    def _channel_scan(self, timestamps: torch.Tensor, jumps: torch.Tensor,
                      Z0: Optional[torch.Tensor], D0: Optional[torch.Tensor]):
        """Left / right limits of Z and D over a window.

            Z_left(i)  = exp(-omega dt_i) Z_right(i-1),   Z_right(i) = Z_left(i) + J_i
            D_left(i)  = exp(-2 omega dt_i) D_right(i-1), D_right(i) = D_left(i) + J_i^2

        with right(-1) the carried state.  Returns right [B, N+1, 2R] (index 0
        = carried state) and left [B, N, 2R], each packed [Z | D].
        """
        B, N = timestamps.shape
        out_dtype = timestamps.dtype
        wide = torch.float32 if timestamps.device.type == "mps" else torch.float64
        t = timestamps.to(wide)
        prev_t = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], dim=1)
        dt = (t - prev_t).clamp(min=0.0, max=self.max_dt)                           # [B, N]
        omega = self.omega.to(device=t.device, dtype=wide)
        a1 = torch.exp(-(dt.unsqueeze(-1) * omega))                                 # [B, N, R]
        a2 = a1 * a1
        J = jumps.to(wide)
        J2 = J * J
        zeros = torch.zeros(B, 1, self.R, device=t.device, dtype=wide)
        J_prev = torch.cat([zeros, J[:, :-1]], dim=1)
        J2_prev = torch.cat([zeros, J2[:, :-1]], dim=1)
        Z0w = zeros[:, 0] if Z0 is None else Z0.to(wide)
        D0w = zeros[:, 0] if D0 is None else D0.to(wide)
        Z_left = self._scan_doubling(Z0w, a1, a1 * J_prev)                          # [B, N, R]
        D_left = self._scan_doubling(D0w, a2, a2 * J2_prev)
        Z_right = torch.cat([Z0w.unsqueeze(1), Z_left + J], dim=1)                  # [B, N+1, R]
        D_right = torch.cat([D0w.unsqueeze(1), D_left + J2], dim=1)
        right = torch.cat([Z_right, D_right], dim=-1).to(out_dtype)
        left = torch.cat([Z_left, D_left], dim=-1).to(out_dtype)
        if self.collect_stats:
            self._accumulate_stats(dt, a2, Z_right, D_right, J2, jumps)
        return right, left

    # ------------------------------------------------------------- state plumbing
    def _unpack_old(self, old_states):
        base_old, Z0, D0 = None, None, None
        if old_states is not None:
            L, H, R = self.num_layers, self.recurrent_hidden_size, self.R
            E = 2 * R
            if old_states.dim() == 3:
                base_old = old_states
            elif old_states.shape[-1] in (L * H + E, (2 * L - 1) * H + E):
                Z0 = old_states[:, -E:-R]
                D0 = old_states[:, -R:]
                base_old = old_states[:, : L * H].reshape(-1, L, H)
            else:
                raise ValueError(f"SS2P2I old_states shape {tuple(old_states.shape)} unrecognized")
        return base_old, Z0, D0

    def get_states_and_event_left_states(self, marks, timestamps, old_states=None):
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        base_old, Z0, D0 = self._unpack_old(old_states)
        right_b, left_b = super().get_states_and_event_left_states(
            marks, timestamps, old_states=base_old)
        jumps = self._jumps(marks, left_b)
        right_c, left_c = self._channel_scan(timestamps.to(right_b.dtype), jumps, Z0, D0)
        return torch.cat([right_b, right_c], dim=-1), torch.cat([left_b, left_c], dim=-1)

    def get_states(self, marks, timestamps, old_states=None):
        return self.get_states_and_event_left_states(marks, timestamps, old_states=old_states)[0]

    def get_event_left_states(self, marks, timestamps, old_states=None):
        return self.get_states_and_event_left_states(marks, timestamps, old_states=old_states)[1]

    def _decay_channel(self, c_right: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Eq. (11): closed-form relaxation of [Z | D] over elapsed time dt (broadcast on [...])."""
        R = self.R
        omega = self.omega.to(device=dt.device, dtype=dt.dtype)
        a1 = torch.exp((-(dt.unsqueeze(-1) * omega)).clamp(min=-80.0))
        return torch.cat([c_right[..., :R] * a1, c_right[..., R:] * a1 * a1], dim=-1)

    def get_hidden_h(self, state_values, state_times, timestamps):
        if state_times.dim() == 3:
            state_times = state_times.squeeze(-1)
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        E = 2 * self.R
        u = super().get_hidden_h(state_values[..., :-E], state_times, timestamps)   # [B, Mq, H]
        idx = torch.searchsorted(state_times.contiguous(), timestamps.contiguous(), right=True)
        idx = idx.clamp(min=0, max=state_values.shape[1] - 1)
        c_right = state_values[..., -E:].gather(dim=1, index=idx.unsqueeze(-1).expand(-1, -1, E))
        ev_idx = (idx - 1).clamp(min=0, max=state_times.shape[1] - 1)
        prev_t = torch.where(idx > 0, state_times.gather(1, ev_idx), torch.zeros_like(timestamps))
        dt = (timestamps - prev_t).clamp(min=0.0)
        return torch.cat([u, self._decay_channel(c_right, dt).to(u.dtype)], dim=-1)

    def hidden_from_right(self, right_states, dts):
        E = 2 * self.R
        u = super().hidden_from_right(right_states[..., :-E], dts)                  # [B, M, Q, H]
        c = self._decay_channel(right_states[..., -E:].unsqueeze(2), dts.clamp(min=0.0))
        return torch.cat([u, c.to(u.dtype)], dim=-1)

    # ------------------------------------------------------------- diagnostics
    def reset_stats(self) -> None:
        self._stats = {}

    @torch.no_grad()
    def _accumulate_stats(self, dt, a2, Z_right, D_right, J2, jumps) -> None:
        """Time integrals of Z_r^2 and D_r over the window's gaps (closed form)
        and jump second moments.  Gap i starts from right state i-1."""
        omega = self.omega.to(device=dt.device, dtype=dt.dtype)
        w = (1.0 - a2) / (2.0 * omega)                                # int_0^dt e^{-2 omega u} du
        acc = {
            "time": dt.sum(),
            "int_z2": (Z_right[:, :-1] ** 2 * w).sum(dim=(0, 1)),
            "int_d": (D_right[:, :-1] * w).sum(dim=(0, 1)),
            "sum_j2": J2.sum(dim=(0, 1)),
            "n_arrivals": torch.tensor(float(dt.numel()), device=dt.device, dtype=dt.dtype),
            "n_typed": (jumps.abs().sum(dim=-1) > 0).sum().to(dt.dtype),
        }
        for k, v in acc.items():
            self._stats[k] = v if k not in self._stats else self._stats[k] + v

    @torch.no_grad()
    def accumulate_head_stats(self, h_left: torch.Tensor) -> None:
        """Rate-head slope d lambda / d z_raw (in units of varsigma) and cap
        occupancy at event left limits; call with the head inputs of a window."""
        z_raw = self._pre_activation(h_left)
        c = self.wnorm_cap
        z = c - F.softplus(c - z_raw)
        slope = torch.sigmoid(z) * torch.sigmoid(c - z_raw)
        acc = {
            "sum_slope": slope.sum().double(),
            "n_capped": (z_raw > c - 1.0).sum().double(),
            "sum_q": self.channel_term(h_left).sum().double(),
            "n_left": torch.tensor(float(slope.numel()), device=slope.device, dtype=torch.float64),
        }
        for k, v in acc.items():
            self._stats[k] = v if k not in self._stats else self._stats[k] + v

    @torch.no_grad()
    def stats_summary(self) -> Dict[str, object]:
        """Channel diagnostics from the accumulated statistics.

        z2 / d: time averages of Z_r^2 and D_r.  cross_over_self = (z2 - d)/d is
        zero in expectation when marks follow the mark head (Proposition 3); a
        positive value on real data measures sign persistence the mark head
        misses.  n_q: expected rate increments caused by one arrival through
        the self term, varsigma * sum_r E[J_r^2] / (2 omega_r) (rate head in
        its linear regime); n_q_eff scales it by the mean slope of the head.
        """
        s = self._stats
        if not s or float(s.get("time", 0.0)) <= 0:
            return {}
        T = s["time"]
        z2 = (s["int_z2"] / T).tolist()
        d = (s["int_d"] / T).tolist()
        omega = self.omega.to(device=T.device, dtype=T.dtype)
        v = s["sum_j2"] / s["n_arrivals"].clamp_min(1.0)
        scale = float(F.softplus(self.raw_scale))
        n_q = scale * float((v / (2.0 * omega)).sum())
        out = {
            "mode": self.mode,
            "z2": z2, "d": d,
            "cross_over_self": [(a - b) / b if b > 0 else float("nan") for a, b in zip(z2, d)],
            "mean_j2": v.tolist(),
            "n_q": n_q,
            "typed_fraction": float(s["n_typed"] / s["n_arrivals"].clamp_min(1.0)),
            "varsigma": scale,
            "ceiling": scale * float(F.softplus(torch.tensor(float(self.wnorm_cap)))),
        }
        if "n_left" in s and float(s["n_left"]) > 0:
            slope = float(s["sum_slope"] / s["n_left"])
            out.update({"mean_slope": slope, "n_q_eff": n_q * slope,
                        "capped_fraction": float(s["n_capped"] / s["n_left"]),
                        "mean_q_at_events": float(s["sum_q"] / s["n_left"])})
        A = self.amplitudes()
        out["amp_rms_by_channel"] = (A.pow(2).mean(dim=0).sqrt() / self.alpha.to(A.dtype)).tolist()
        # in units of alpha_r: mean amplitude of the signed types along their
        # initial direction (1.0 at init), and RMS amplitude of the unsigned
        # (limit / cancel) types (0.0 at init)
        out["amp_signed_mean"] = [float((self.amp_raw[:, r] * self.type_signs).sum()
                                        / self.type_signs.abs().sum().clamp_min(1.0))
                                  for r in range(self.R)]
        unsigned = self.type_signs == 0
        if bool(unsigned.any()):
            out["amp_unsigned_rms"] = self.amp_raw[unsigned].pow(2).mean(dim=0).sqrt().tolist()
        return out
