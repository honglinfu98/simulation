"""S2P2-style state-space decoder for Volume-Set MTPP.

This is a TFOW-safe first implementation of the S2P2/LLH idea:
real-valued diagonal stable dynamics, set-valued event impulses, continuous-time
left-limit evolution, and a HawkesDecoder-compatible interface.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class S2P2SetDecoder(nn.Module):
    """Real-valued diagonal state-space point-process decoder."""

    intensity_activation = "softplus"

    def __init__(
        self,
        channel_embedding: nn.Embedding,
        time_embedding: Optional[nn.Module],
        recurrent_hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.0,
        input_dependent_dynamics: bool = True,
        min_decay: float = 1e-4,
        max_dt: float = 1e4,
        readout_mode: str = "state",  # "state": legacy (heads read raw top-layer
                                      # state -- unbounded). "output": paper-faithful
                                      # (heads read the LayerNorm'd stack output
                                      # u^{(L)} -- rate-bounded per checkpoint, and
                                      # queries evolve ALL layers per the paper).
        use_scan: bool = False,       # parallel prefix scan over events (layer-by-
                                      # layer) instead of the sequential per-event
                                      # loop; numerically equivalent, O(log N) depth.
        scan_impl: str = "doubling",  # "doubling": Hillis-Steele associative scan
                                      # (the jax.lax.associative_scan operator of
                                      # the reference S2P2/S5 code, in torch).
                                      # "logcse": the reference torch fallback --
                                      # log-space cumsum with complex logs
                                      # (mamba-tiny trick).
    ):
        super().__init__()
        self.channel_embedding = channel_embedding
        self.time_embedding = time_embedding
        self.num_channels, self.channel_embedding_size = self.channel_embedding.weight.shape
        self.recurrent_hidden_size = int(recurrent_hidden_size)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
        self.input_dependent_dynamics = bool(input_dependent_dynamics)
        self.min_decay = float(min_decay)
        self.max_dt = float(max_dt)
        if readout_mode not in ("state", "output"):
            raise ValueError(f"readout_mode must be 'state' or 'output', got {readout_mode!r}")
        self.readout_mode = readout_mode
        self.use_scan = bool(use_scan)
        if scan_impl not in ("doubling", "logcse"):
            raise ValueError(f"scan_impl must be 'doubling' or 'logcse', got {scan_impl!r}")
        self.scan_impl = scan_impl

        H = self.recurrent_hidden_size
        E = self.channel_embedding_size
        L = self.num_layers

        self.input_projections = nn.ModuleList([
            nn.Linear(E if layer == 0 else H, H, bias=False)
            for layer in range(L)
        ])
        self.impulse_projections = nn.ModuleList([
            nn.Linear(E, H, bias=False) for _ in range(L)
        ])
        self.output_projections = nn.ModuleList([
            nn.Linear(H, H, bias=True) for _ in range(L)
        ])
        self.skip_projections = nn.ModuleList([
            nn.Linear(E if layer == 0 else H, H, bias=False)
            for layer in range(L)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(H) for _ in range(L)])
        self.dropout = nn.Dropout(self.dropout_p)

        # S4/HiPPO-style log-spaced decay init (as the S2P2 paper prescribes):
        # timescales 1/delta log-spaced over [0.02s, 60s] so every layer starts
        # with genuinely slow "clock" modes alongside fast ones.  The previous
        # normal(-2.0, 0.25) init clustered all timescales at ~4s and trained
        # checkpoints lost all slow modes, freezing lambda(dt) beyond ~1s gaps.
        t_min, t_max = 0.02, 60.0
        deltas = torch.logspace(math.log10(1.0 / t_max), math.log10(1.0 / t_min), H)
        init_row = torch.log(torch.expm1((deltas - min_decay).clamp_min(1e-4)))
        self.log_decay = nn.Parameter(init_row.unsqueeze(0).repeat(L, 1).clone())
        if self.input_dependent_dynamics:
            self.dynamic_decay = nn.ModuleList([
                nn.Linear(E if layer == 0 else H, H, bias=True)
                for layer in range(L)
            ])
        else:
            self.dynamic_decay = None

        self.init_state = nn.Parameter(torch.zeros(L, H))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for mod in list(self.input_projections) + list(self.impulse_projections) + list(self.output_projections) + list(self.skip_projections):
            nn.init.xavier_uniform_(mod.weight)
            if getattr(mod, "bias", None) is not None:
                nn.init.zeros_(mod.bias)
        if self.dynamic_decay is not None:
            for mod in self.dynamic_decay:
                nn.init.xavier_uniform_(mod.weight, gain=0.1)
                nn.init.constant_(mod.bias, 0.0)

    def _event_embedding(self, marks: torch.Tensor) -> torch.Tensor:
        m = marks.to(self.channel_embedding.weight.dtype)      # float32 in production
        emb_sum = torch.matmul(m, self.channel_embedding.weight)
        count = m.sum(dim=-1, keepdim=True).clamp_min(1.0)
        return emb_sum / count

    def _base_decay(self, layer: int) -> torch.Tensor:
        return F.softplus(self.log_decay[layer]) + self.min_decay

    def branching_proxy(self) -> torch.Tensor:
        """Differentiable proxy for the per-event branching mass (Hawkes rho).

        Per mode d of layer l: impulse gain ||E_d|| x output gain ||C_d||,
        integrated over the kernel lifetime (1/delta_d), scaled by the typical
        event-embedding norm.  Summed over modes/layers, normalized by hidden
        size so values are O(1)-O(10).  Embeddings are detached: the penalty
        should shrink kernel mass, not the channel embeddings shared with the
        set head.  Used by the subcritical training objective:
            loss += w * relu(branching_proxy() - rho_max)^2
        """
        alpha_bar = self.channel_embedding.weight.detach().norm(dim=1).mean()
        total = None
        for layer in range(self.num_layers):
            e = self.impulse_projections[layer].weight.norm(dim=1)   # [H]
            c = self.output_projections[layer].weight.norm(dim=0)    # [H]
            delta = self._base_decay(layer)                          # [H]
            rho_l = (alpha_bar * e * c / delta).sum() / self.recurrent_hidden_size
            total = rho_l if total is None else total + rho_l
        return total

    def _decay(self, layer: int, u_left: torch.Tensor) -> torch.Tensor:
        decay = self._base_decay(layer).to(device=u_left.device, dtype=u_left.dtype)
        if self.dynamic_decay is not None:
            gate = F.softplus(self.dynamic_decay[layer](u_left)).clamp(min=0.05, max=20.0)
            return decay.unsqueeze(0) * gate
        return decay.unsqueeze(0).expand(u_left.shape[0], -1)

    def _evolve_layer(self, x_right: torch.Tensor, u_left: torch.Tensor, dt: torch.Tensor, layer: int) -> torch.Tensor:
        dt = dt.clamp(min=0.0, max=self.max_dt)
        decay = self._decay(layer, u_left)
        abar = torch.exp((-decay * dt).clamp(min=-40.0, max=0.0))
        projected_u = self.input_projections[layer](u_left)
        return abar * x_right + (1.0 - abar) * projected_u

    def _layer_output(self, x_left: torch.Tensor, u_left: torch.Tensor, layer: int) -> torch.Tensor:
        y = self.output_projections[layer](x_left)
        residual = self.skip_projections[layer](u_left)
        return self.norms[layer](residual + self.dropout(F.gelu(y)))

    def _step(self, layer_states, u0, alpha, dt, add_impulse: bool):
        next_layer_states = []
        u = u0
        for layer in range(self.num_layers):
            x_left = self._evolve_layer(layer_states[layer], u, dt, layer)
            impulse = self.impulse_projections[layer](alpha)
            x_right = x_left + impulse if add_impulse else x_left
            next_layer_states.append(x_right)
            u = self._layer_output(x_left, u, layer)
        return next_layer_states, u

    def _initial_layer_states(self, batch_size: int, device, dtype, old_states=None):
        if old_states is None:
            return [self.init_state[layer].to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1) for layer in range(self.num_layers)]
        if old_states.dim() == 3:
            return [old_states[:, layer, :].to(device=device, dtype=dtype) for layer in range(self.num_layers)]
        layer_states = [self.init_state[layer].to(device=device, dtype=dtype).unsqueeze(0).expand(batch_size, -1) for layer in range(self.num_layers)]
        layer_states[-1] = old_states.to(device=device, dtype=dtype)
        return layer_states

    # -- parallel prefix scan over events --------------------------------
    @staticmethod
    def _scan_doubling(x0: torch.Tensor, abar: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Inclusive scan of x_i = abar_i * x_{i-1} + c_i (Hillis-Steele).

        This is the associative operator (a,c) o (a',c') = (a a', a' c + c')
        that the reference S2P2/S5 implementation feeds to
        jax.lax.associative_scan, realized in torch by recursive doubling:
        log2(N) tensor steps, each elementwise -- fully parallel over events.
        x0 [B,H]; abar, c [B,N,H] -> x_right [B,N,H]."""
        A, Bv = abar, c
        n, shift = abar.shape[1], 1
        while shift < n:
            A_prev = F.pad(A[:, :-shift], (0, 0, shift, 0), value=1.0)
            B_prev = F.pad(Bv[:, :-shift], (0, 0, shift, 0), value=0.0)
            Bv = A * B_prev + Bv
            A = A * A_prev
            shift *= 2
        return A * x0.unsqueeze(1) + Bv

    @staticmethod
    def _scan_logcse(x0: torch.Tensor, abar: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Reference-faithful torch scan: log-space cumsum with complex logs
        (the mamba-tiny trick the official S2P2 torch code points to).
        x_i = exp(L*_i) * cumsum_j<=i exp(log c_j - L*_j), L*_i = cumsum log abar.

        WARNING: numerically unusable for THIS decoder (max-abs errors ~1e2 vs
        the sequential loop): our per-step inputs (1-abar)*W u are dense and
        signed, and the signed complex-exponential cumsum cancels
        catastrophically in fp32.  Kept for reference/documentation; training
        uses the exact 'doubling' associative scan."""
        z = torch.cat([x0.unsqueeze(1), c], dim=1)                     # [B,N+1,H]
        zlog = torch.complex(z.abs().clamp_min(1e-38).log(),
                             (z < 0).to(z.dtype) * math.pi)
        log_abar = abar.clamp_min(1e-38).log()
        Lstar = F.pad(log_abar.cumsum(dim=1), (0, 0, 1, 0))            # [B,N+1,H]
        w = zlog - Lstar
        m = w.real.cummax(dim=1).values                                # stabilizer
        lcse = torch.log(torch.exp(w - m).cumsum(dim=1)) + m
        return (lcse + Lstar).exp().real[:, 1:]

    def _states_scan(self, marks: torch.Tensor, timestamps: torch.Tensor, old_states=None):
        """Layer-by-layer parallel-scan equivalent of the sequential loop in
        get_states_and_event_left_states (identical semantics, incl. the
        anti-leakage left-limit rule: layer inputs at step i come from lower-
        layer LEFT states at t_i, which never see the current event set)."""
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        marks = marks.float()
        B, N = timestamps.shape
        device, dtype = timestamps.device, timestamps.dtype
        alpha_all = self._event_embedding(marks).to(dtype=dtype)       # [B,N,E]
        layer_states = self._initial_layer_states(B, device, dtype, old_states)
        scan = self._scan_doubling if self.scan_impl == "doubling" else self._scan_logcse

        prev_t = F.pad(timestamps[:, :-1], (1, 0))
        dt = (timestamps - prev_t).clamp(min=0.0, max=self.max_dt).unsqueeze(-1)  # [B,N,1]
        paper = (getattr(self, "readout_mode", "state") == "output")

        U = torch.zeros(B, N, self.channel_embedding_size, device=device, dtype=dtype)
        xs_right, xs_left, held = [], [], []
        for layer in range(self.num_layers):
            decay = self._decay(layer, U)                              # [B,N,H]
            abar = torch.exp((-decay * dt).clamp(min=-40.0, max=0.0))
            wu = self.input_projections[layer](U)
            imp = self.impulse_projections[layer](alpha_all)
            x_right = scan(layer_states[layer], abar, (1.0 - abar) * wu + imp)
            x_right_prev = torch.cat([layer_states[layer].unsqueeze(1),
                                      x_right[:, :-1]], dim=1)
            x_left = abar * x_right_prev + (1.0 - abar) * wu
            xs_right.append(x_right)
            xs_left.append(x_left)
            U = self._layer_output(x_left, U, layer)                   # pointwise
            if paper and layer < self.num_layers - 1:
                held.append(U)
        left_outputs = U if paper else xs_left[-1]

        if paper:
            # initial packed anchor (identical to the loop's construction)
            zero_u0 = torch.zeros(B, self.channel_embedding_size, device=device, dtype=dtype)
            u0 = zero_u0
            held0 = []
            for layer in range(self.num_layers):
                u0 = self._layer_output(layer_states[layer], u0, layer)
                if layer < self.num_layers - 1:
                    held0.append(u0)
            first = torch.cat(list(layer_states) + held0, dim=-1).unsqueeze(1)
            rest = torch.cat(xs_right + held, dim=-1)
            right_states = torch.cat([first, rest], dim=1)
        else:
            right_states = torch.cat([layer_states[-1].unsqueeze(1), xs_right[-1]], dim=1)
        return right_states, left_outputs

    def get_states_and_event_left_states(self, marks: torch.Tensor, timestamps: torch.Tensor, old_states=None):
        """Return post-event/right states and event-time left-limit states in one pass.

        right_states: [B, N+1, H] includes the initial state then right-limit states.
        left_states:  [B, N, H] contains the top-layer state immediately before
        each current event/set impulse and is the safe state for event likelihoods.
        """
        if getattr(self, "use_scan", False):
            return self._states_scan(marks, timestamps, old_states=old_states)
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        marks = marks.float()
        B, N = timestamps.shape
        device, dtype = timestamps.device, timestamps.dtype
        alpha_all = self._event_embedding(marks).to(dtype=dtype)
        layer_states = self._initial_layer_states(B, device, dtype, old_states)

        right_outputs = [layer_states[-1]]
        left_outputs = []
        prev_t = torch.zeros(B, 1, device=device, dtype=dtype)
        zero_event_input = torch.zeros(B, self.channel_embedding_size, device=device, dtype=dtype)
        paper = (getattr(self, "readout_mode", "state") == "output")
        if paper:
            # Initial packed anchor: all-layer states + held inter-layer inputs
            # (outputs computed from the initial states with zero event input).
            u0 = zero_event_input
            held0 = []
            for layer in range(self.num_layers):
                u0 = self._layer_output(layer_states[layer], u0, layer)
                if layer < self.num_layers - 1:
                    held0.append(u0)
            right_outputs = [torch.cat(list(layer_states) + held0, dim=-1)]
        for i in range(N):
            dt = (timestamps[:, i:i+1] - prev_t).clamp(min=0.0)
            alpha = alpha_all[:, i, :]
            next_layer_states = []
            # Critical anti-leakage rule: the pre-event/left-limit evolution to
            # t_i must depend only on past right states and elapsed time, not on
            # the current event embedding alpha_i.  The current set is used only
            # for the impulse that creates the post-event/right state.
            u = zero_event_input
            top_left = None
            held = []
            for layer in range(self.num_layers):
                x_left = self._evolve_layer(layer_states[layer], u, dt, layer)
                if layer == self.num_layers - 1:
                    top_left = x_left
                impulse = self.impulse_projections[layer](alpha)
                x_right = x_left + impulse
                next_layer_states.append(x_right)
                u = self._layer_output(x_left, u, layer)
                if layer < self.num_layers - 1:
                    held.append(u)
            # paper-faithful: heads consume the normalized stack output u^{(L)};
            # legacy: raw top-layer left state.
            left_outputs.append(u if paper else top_left)
            layer_states = next_layer_states
            if paper:
                right_outputs.append(torch.cat(list(layer_states) + held, dim=-1))
            else:
                right_outputs.append(layer_states[-1])
            prev_t = timestamps[:, i:i+1]
        return torch.stack(right_outputs, dim=1), torch.stack(left_outputs, dim=1)

    def get_event_left_states(self, marks: torch.Tensor, timestamps: torch.Tensor, old_states=None):
        """Return left-limit top-layer states immediately before each event."""
        _, left_states = self.get_states_and_event_left_states(marks, timestamps, old_states=old_states)
        return left_states

    def get_states(self, marks: torch.Tensor, timestamps: torch.Tensor, old_states=None):
        right_states, _ = self.get_states_and_event_left_states(marks, timestamps, old_states=old_states)
        return right_states

    def get_hidden_h(self, state_values: torch.Tensor, state_times: torch.Tensor, timestamps: torch.Tensor):
        if state_times.dim() == 3:
            state_times = state_times.squeeze(-1)
        if timestamps.dim() == 3:
            timestamps = timestamps.squeeze(-1)
        B, M = timestamps.shape

        idx = torch.searchsorted(state_times.contiguous(), timestamps.contiguous(), right=True)
        idx = idx.clamp(min=0, max=state_values.shape[1] - 1)
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, state_values.shape[-1])
        top_right = state_values.gather(dim=1, index=gather_idx)

        event_idx = (idx - 1).clamp(min=0, max=state_times.shape[1] - 1)
        prev_event_time = state_times.gather(dim=1, index=event_idx)
        prev_time = torch.where(idx > 0, prev_event_time, torch.zeros_like(timestamps))
        dt = (timestamps - prev_time).clamp(min=0.0).reshape(B * M, 1)

        packed = top_right.reshape(B * M, -1)
        return self._query_from_packed(packed, dt).reshape(B, M, -1)

    def _query_from_packed(self, packed: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Head input at elapsed time dt after a packed RIGHT state.

        packed [M, D], dt [M, 1] (>= 0) -> [M, H].  With consistent_query_path
        only the first L*H columns (the layer states) are read, so callers may
        pass just those.
        """
        if getattr(self, "readout_mode", "state") == "output":
            # Paper-faithful query path: evolve ALL layers from their right
            # limits (ZOH: inter-layer inputs held at their event-time values),
            # then recompute the output stack bottom-up from the evolved
            # states.  Heads receive the LayerNorm'd u^{(L)} -- rate-bounded.
            L, H = self.num_layers, self.recurrent_hidden_size
            xs = [packed[:, l*H:(l+1)*H] for l in range(L)]
            zero_u0 = packed.new_zeros((packed.shape[0], self.channel_embedding_size))
            u_new = zero_u0
            # consistent_query_path (opt-in, default False): drive layer l>0
            # with the lower layer's FRESH evolved output u_new (the training
            # semantics) instead of the packed pre-impulse hold from the
            # previous event. Off by default so locked checkpoints and paper
            # numbers are untouched; the wash-trading arm switches it on.
            consistent = bool(getattr(self, "consistent_query_path", False))
            helds = None if consistent else [packed[:, (L+j)*H:(L+j+1)*H] for j in range(L - 1)]
            for layer in range(L):
                if consistent or layer == 0:
                    u_in = u_new
                else:
                    u_in = helds[layer - 1]
                x_tau = self._evolve_layer(xs[layer], u_in, dt, layer)
                u_new = self._layer_output(x_tau, u_new, layer)
            return u_new
        layer = self.num_layers - 1
        zero_u = packed.new_zeros((packed.shape[0], self.input_projections[layer].in_features))
        return self._evolve_layer(packed, zero_u, dt, layer)

    def hidden_from_right(self, right_states: torch.Tensor, dts: torch.Tensor) -> torch.Tensor:
        """Head inputs at offsets ``dts`` after given right states, with no
        timestamp lookup.

        right_states [B, M, D] are packed right-limit states (state after an
        event, or a carried state); dts [B, M, Q] >= 0 are elapsed times since
        that state.  Returns [B, M, Q, H]: row (b, m, q) is what get_hidden_h
        returns for a query dts[b, m, q] after right state m, provided no
        later event intervenes.  Used by the per-gap compensator quadrature,
        where the lookup by timestamp is both wasteful and ambiguous for
        events that share a timestamp.
        """
        B, M, Q = dts.shape
        cols = right_states.shape[-1]
        if (getattr(self, "readout_mode", "state") == "output"
                and bool(getattr(self, "consistent_query_path", False))):
            cols = self.num_layers * self.recurrent_hidden_size     # held anchors unused
        packed = right_states[..., :cols].unsqueeze(2).expand(B, M, Q, cols).reshape(B * M * Q, cols)
        out = self._query_from_packed(packed, dts.reshape(B * M * Q, 1).clamp(min=0.0))
        return out.reshape(B, M, Q, -1)
