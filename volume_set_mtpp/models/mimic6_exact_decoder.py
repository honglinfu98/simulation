"""mimic6_exact -- the exact pooled ensemble of mimic6.

The user's arrangement of 2026-12-16 ("Build the exact pooled ensemble and call
it mimic6_exact").  mimic6 gives the rates of s emitters and, at an arrival,
the state one emitter has after a click to all s of them.  Here the gain is a
whole number of emitters that each keep their own state:

    ensemble   s emitters of mimic6 (a ground level and K colours x M memories each), every
               one read by its own K detectors; the K s click streams are pooled into one
               record of (time, type).  Emitter i has the state (g_i, psi_i [K, M]) of any norm
    learned    reference amplitudes beta_c > 0; tables a, c [K, K, M]; kick layer; the
               backbone.  The number of emitters is fixed (no gain is learned)

    X1  rates       rate_c = sum_i r_c(i),  r_c(i) = [ (A_c(i) + beta_c g_i)^2 + beta_c^2 E_i ] / (g_i^2 + E_i)
                    (C1, C2 of mimic6 for every emitter, no factor s)
    X2  quiet gap   every emitter follows C4:  psi_i <- exp(-omega u) psi_i,
                    g_i <- g_i - sum_c beta_c sum_m (2 / sqrt(gamma_m)) (1 - exp(-omega_m u)) psi_i,cm
    X3  compensator sum_i [ B u - log( n_i(u) / n_i(0) ) ],  n_i = g_i^2 + E_i   (C5 for every emitter)
    X4  arrival e   ONE emitter j clicked: (g_j, psi_j) <- (A_e(j) + beta_e g_j, beta_e psi_j)  (C6);
                    the other s - 1 keep their state.  The record does not name j: given the
                    states it is emitter i with probability r_e(i) / rate_e
    X5  feedback    psi_i <- psi_i + g_i k for EVERY emitter, k the centred kick of C7 with
                    p = rate_c / sum rate (the pooled marks at the left limit, detached)

With s = 1 these are the rules of mimic6 at gain 1.  For s emitters X1-X4 are
the textbook rules of the whole system (independent emitters under continuous
homodyne counting); the feedback X5 is applied by a controller that sees every
click.  kappa of the rollouts is the number of emitters: a rollout at kappa
runs round(kappa s) emitters, which is exact as well.

The hidden emitter.  The likelihood of the pooled record is a sum over the
paths j_1, j_2, ... of clicked emitters.  The decoder draws one path, each j_n
from its exact conditional law given the path so far (X4), and scores

    log w = sum_n log rate_{e_n}(t_n-) - sum_gaps X3

along it.  E[w] over the drawn paths is the likelihood of the record, so
log w is an unbiased draw of a lower bound of the log-likelihood.  The spread
of log w over paths is measured by the tests and by `label_spread`.  The
gradient is that of log w for the drawn path (the path itself is not
differentiated).

Computation.  The states are [B, s, K, M]: a window costs s times a mimic6
window and cannot keep an autograd graph.  A window is swept forwards without
gradients (states saved every `ckpt` arrivals), then backwards: every chunk is
rebuilt from its saved state and the adjoint of the states is carried arrival
by arrival.  Per arrival the large tensors meet three products per lane
(_products: the light and the drift of g, psi S and psi Q, from which the
energy and the energy released are sums over an emitter's amplitudes, so that
no matrix per emitter is formed) and the update; their adjoints are written
out, and everything else is a small graph per emitter that autograd
differentiates.  The result reaches the parameters through the kicks (tables,
kick layer, backbone) and the reference amplitudes.

Between arrivals the total rate of an emitter depends on its state through
G_i = psi_i^T psi_i [M, M], beta^T psi_i [M] and g_i only (91 numbers), so the
thinning rounds of the sampler and the time grid of the evaluator do not touch
the K M amplitudes.

Carried state (flat, float32, after the backbone's columns): for every emitter
[g_i / sqrt(n_i) - 1 | psi_i / sqrt(n_i)], so that zeros are the ground state.
"""
from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from typing import Dict, Optional, Sequence

import torch

from .mimic6_decoder import DEFAULT_MEMORIES, RATE_FLOOR, STORED_FLOOR, Mimic6Decoder
from .ss2p2_decoder import SS2P2SetDecoder

__all__ = ["Mimic6ExactDecoder", "DEFAULT_MEMORIES"]


@contextlib.contextmanager
def full_precision_products():
    """float32 products at full float32 precision.  train.py --allow-tf32 lets CUDA round the
    inputs of float32 matrix products to 10 bits for the backbone; the amplitudes of the
    emitters are float32 and their products (the light, the Gram matrices) must not be."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


class Mimic6ExactDecoder(Mimic6Decoder):
    is_mimic6 = False                 # its states are not those of mimic6: every consumer has its own branch
    is_mimic6_exact = True
    ensemble_window = True            # scored through window_terms (compute_loss, evaluator, warm starts)
    consistent_query_path = True
    takes_gaps = True
    closed_compensator = True
    model_tag = "mimic6_exact"        # the name in the diagnostics and in the sampler's statistics
    pulse = False                     # X5 as written (psi_i + g_i k); True: the drive pulse of mimic6_v4
    eval_paths = 1                    # paths of clicked emitters the streaming evaluator follows
    learn_gain = False                # the number of emitters is a fixed count; True (mimic6_v4): a learned
                                      # gain s, round(s) stored emitters that each carry the weight s / round(s)

    def __init__(self, *args, emitters: int = 0, ens_single: bool = True, ckpt: int = 32,
                 state_bytes: float = 6e9, **kwargs):
        kwargs.pop("click", None)
        super().__init__(*args, click=True, **kwargs)
        sc = dict(self.init_scales)
        s0 = float(sc["gain"])
        s = int(emitters) if int(emitters or 0) > 0 else max(1, int(round(s0)))
        # the starting scales of mimic6 with the gain set to the number of emitters:
        # s beta_c^2 and s k^T S k (stored arrivals per kick) are kept
        f = math.sqrt(s0 / s)
        self.alpha.mul_(f)
        self.kick_unit.mul_(f)
        self.log_ref0.copy_(torch.tensor([0.5 * math.log(r / s) for r in sc["reference_rates"]], dtype=torch.float64))
        sc.update(gain=float(s), emitters=s, alpha=[a * f for a in sc["alpha"]],
                  kick_unit=[a * f for a in sc["kick_unit"]])
        self.init_scales = sc
        if self.learn_gain:                                # mimic6_v4: the gain of mimic6, learned; it starts at the count
            with torch.no_grad():
                self.log_gain.fill_(math.log(s))
        else:
            del self.log_gain                              # no gain is learned: s is a count
        self.register_buffer("n_emitters", torch.tensor(s, dtype=torch.long))
        self.max_emitters = s                              # learn_gain: the largest count recount() may set
        self.ens_single = bool(ens_single)                 # psi in float32 (everything else is wide)
        self.ckpt = max(1, int(ckpt))                      # arrivals between saved states of the backward sweep
        self.stats_every = 16                              # diagnostics that need every emitter's Gram matrix: every 16th arrival
        self.state_bytes = float(state_bytes)              # memory the saved states of one lane group may take
        self.count_untyped = True                          # set by the model: log lambda at untyped rows too
        self._label_gen: Optional[torch.Generator] = None

    # ------------------------------------------------------------- parameters
    @property
    def emitters(self) -> int:
        return int(self.n_emitters)

    @property
    def carry_extra_dim(self) -> int:
        """Columns of the carried row after the backbone's: one state per stored emitter."""
        return self.emitters * (1 + self.n)

    @carry_extra_dim.setter
    def carry_extra_dim(self, value) -> None:              # mimic6 sets its own width; the count decides here
        pass

    def gain(self) -> torch.Tensor:
        """The number of emitters: the count, or with learn_gain the learned gain s (a real number)."""
        w = self._wide(self.ref_raw.device)
        if self.learn_gain:
            return torch.exp(self.log_gain).to(w)
        return self.n_emitters.to(w)

    def weight(self) -> float:
        """What one stored emitter stands for: s / N emitters.  1 when the number of emitters is
        a count; with learn_gain within 1 / (2 N) of 1 after recount() (unless N is at its cap)."""
        if not self.learn_gain:
            return 1.0
        return float(torch.exp(self.log_gain.detach().double())) / float(self.emitters)

    @torch.no_grad()
    def recount(self) -> int:
        """learn_gain: the stored emitters follow the learned gain, N = round(s), at least 1 and
        at most max_emitters.  Called when the module changes between training and evaluation
        and before every training window; states carried with another count are resized."""
        if self.learn_gain:
            s = float(torch.exp(self.log_gain.detach().double()))
            if not math.isfinite(s):
                raise RuntimeError(f"the learned gain is not finite (log gain {float(self.log_gain)})")
            n = int(min(max(1, round(s)), int(self.max_emitters)))
            if n != int(self.n_emitters):
                self.n_emitters.fill_(n)
        return self.emitters

    def train(self, mode: bool = True):
        out = super().train(mode)
        if self.learn_gain and "n_emitters" in self._buffers:
            self.recount()
        return out

    def _ens_dtype(self, device) -> torch.dtype:
        return torch.float32 if (self.ens_single or device.type == "mps") else torch.float64

    # ------------------------------------------------------------- carried state
    def cold_ensemble(self, B: int, s: int, device):
        w = self._wide(device)
        return (torch.ones(B, s, device=device, dtype=w),
                torch.zeros(B, s, self.K, self.M, device=device, dtype=self._ens_dtype(device)))

    def ensemble_from_flat(self, flat: torch.Tensor):
        """[B, s (1 + K M)] -> g [B, s] (wide), psi [B, s, K, M]."""
        B = flat.shape[0]
        s = flat.shape[-1] // (1 + self.n)
        if s * (1 + self.n) != flat.shape[-1]:
            raise ValueError(f"carried ensemble has width {flat.shape[-1]}, not a multiple of {1 + self.n}")
        g = flat[:, :s].to(self._wide(flat.device)) + 1.0
        psi = flat[:, s:].reshape(B, s, self.K, self.M).to(self._ens_dtype(flat.device)).clone()
        return g, psi

    def ensemble_to_flat(self, g: torch.Tensor, psi: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """(g, psi) of any norm -> [B, s (1 + K M)] float32, every emitter with unit norm."""
        G = self._gram(psi, g.dtype)
        nrm = torch.sqrt(g * g + torch.einsum("bsmn,mn->bs", G, C.S).clamp(min=0.0))
        return torch.cat([(g / nrm - 1.0).float(),
                          (psi / nrm.to(psi.dtype).view(*nrm.shape, 1, 1)).reshape(g.shape[0], -1).float()], dim=1)

    def cold_carry(self, B: int, device, s: Optional[int] = None) -> torch.Tensor:
        """The carried row of a cold start: the backbone's learned start, every emitter in its ground state."""
        s = self.emitters if s is None else int(s)
        init = self.init_state.detach().reshape(1, -1).to(device).float()
        return torch.cat([init.expand(B, -1), init.new_zeros(B, s * (1 + self.n))], dim=1)

    def _unpack_old(self, old_states):
        """-> (backbone old states [B, L, H] or None, flat ensemble [B, s (1 + K M)] or None)."""
        if old_states is None:
            return None, None
        L, H = self.num_layers, self.recurrent_hidden_size
        if old_states.dim() == 3:
            return old_states, None
        W, per = old_states.shape[-1], 1 + self.n
        fits = [d for d in (L * H, (2 * L - 1) * H) if W > d and (W - d) % per == 0]
        if len(fits) == 2:                                  # only with toy sizes: prefer the trained count
            fits = [d for d in fits if (W - d) // per == self.emitters] or fits[:1]
        if not fits:
            raise ValueError(f"mimic6_exact old_states shape {tuple(old_states.shape)} unrecognized")
        d = fits[0]
        return old_states[:, : L * H].reshape(-1, L, H), old_states[:, d:]

    # ------------------------------------------------------------- one arrival, every emitter
    @staticmethod
    def _gram(psi: torch.Tensor, wide: torch.dtype) -> torch.Tensor:
        """G_i = psi_i^T psi_i, [B, s, M, M] (wide)."""
        return (psi.transpose(-1, -2) @ psi).to(wide)

    def _consts(self, dtype=None, device=None) -> SimpleNamespace:
        """The constants of mimic6 and b2 = beta^2."""
        C = super()._consts(dtype, device)
        C.b2 = C.b * C.b
        C.w = self.weight()                # the weight of one stored emitter (1 unless the gain is learned)
        return C

    def _factors(self, u: torch.Tensor, C: SimpleNamespace) -> SimpleNamespace:
        """What a quiet interval of length u [...] needs: d = exp(-omega u) [..., M]; W2 [..., M, 2]
        (columns sqrt(gamma) d and (2 / sqrt(gamma)) (1 - d): the light at its end and the
        drift of g); Q = S - D S D [..., M, M], the form of the energy it releases, from
        expm1 so that short intervals do not cancel."""
        e = u.unsqueeze(-1) * C.om
        d = torch.exp(-e)
        lost = -torch.expm1(-e)
        pair = C.om.unsqueeze(0) + C.om.unsqueeze(1)
        return SimpleNamespace(d=d, W2=torch.stack([C.sg * d, C.q * lost], dim=-1),
                               Q=-C.S * torch.expm1(-(u.unsqueeze(-1).unsqueeze(-1) * pair)))

    @staticmethod
    def _products(psi: torch.Tensor, W2: torch.Tensor, S: torch.Tensor, Q: torch.Tensor, wide: torch.dtype):
        """What the left limit needs from the amplitudes psi [b, s, K, M], in three products per
        lane and no matrix per emitter: A, At [b, s, K] (wide), E0 = sum_c psi_c S psi_c^T and
        mdE = sum_c psi_c Q psi_c^T = E(0) - E(u) [b, s] (wide), and Ts = psi S, Tq = psi Q
        [b, s K, M], which the adjoint reads again."""
        b, s, K, M = psi.shape
        X = psi.reshape(b, s * K, M)
        Y2 = (X @ W2).reshape(b, s, K, 2).to(wide)
        Ts, Tq = X @ S, X @ Q
        E0 = (X * Ts).view(b, s, K * M).sum(dim=-1, dtype=wide)
        mdE = (X * Tq).view(b, s, K * M).sum(dim=-1, dtype=wide)
        return Y2[..., 0], Y2[..., 1], E0, mdE, Ts, Tq

    @staticmethod
    def _unproducts(mu_psi, Ts, Tq, W2, gA, gAt, gE0, gm) -> None:
        """mu_psi += the adjoint of _products: from the adjoints of A, At [b, s, K] and of E0,
        mdE [b, s] (S and Q are symmetric: d E0 / d psi = 2 psi S)."""
        b, s, K, M = mu_psi.shape
        ed = mu_psi.dtype
        mu_psi.addcmul_(Ts.view(b, s, K, M), (2.0 * gE0).to(ed).view(b, s, 1, 1))
        mu_psi.addcmul_(Tq.view(b, s, K, M), (2.0 * gm).to(ed).view(b, s, 1, 1))
        mu_psi.view(b, s * K, M).baddbmm_(torch.stack([gA, gAt], dim=-1).to(ed).view(b, s * K, 2), W2.transpose(1, 2))

    @staticmethod
    def _left(g, E0, mdE, A, At, b, b2) -> SimpleNamespace:
        """Left limit of every emitter after a quiet interval (X1-X3).

        g, E0, mdE [b, s]: the ground amplitude and the energy at its start, the energy it
        released; A / At [b, s, K]: the light at its end and the drift of g, per colour; b =
        beta [K], b2 = beta^2.  Returns g_u, E_u, n2 (the squared norm at the end), comp (-log
        of the norm ratio, per emitter) and r [b, s, K]."""
        D = At @ b
        g_u = g - D
        Eu = (E0 - mdE).clamp(min=0.0)
        n0 = torch.addcmul(E0, g, g)
        x = torch.addcmul(mdE, D, torch.sub(D, g, alpha=2.0), value=-1.0)        # n0 - n(u) = mdE - D (D - 2 g)
        comp = -torch.log1p((-(x / n0)).clamp(min=-1.0 + 1e-300))
        n2 = torch.addcmul(Eu, g_u, g_u).clamp(min=1e-300)
        amp = torch.addcmul(A, b, g_u.unsqueeze(-1))
        r = torch.addcmul(amp * amp, b2, Eu.unsqueeze(-1)) / n2.unsqueeze(-1) + RATE_FLOOR
        return SimpleNamespace(g_u=g_u, E_u=Eu, n2=n2, comp=comp, r=r, amp=amp)

    @staticmethod
    def _click(L: SimpleNamespace, b: torch.Tensor, b2: torch.Tensor, e: torch.Tensor, ty: Optional[torch.Tensor],
               j: torch.Tensor):
        """X4 for emitter j [b] of every lane: (g_new [b, s], c [b]); psi_j is multiplied by c.
        The clicked emitter leaves with unit norm.  Rows with ty False are left as they are
        (ty None: every row is an arrival with a type)."""
        ar = torch.arange(j.shape[0], device=j.device)
        be = b[e]
        amp_j = L.amp[ar, j, e]
        root = torch.sqrt(torch.addcmul(amp_j * amp_j, b2[e], L.E_u[ar, j]))
        g_j, c = amp_j / root, be / root
        if ty is not None:
            g_j = torch.where(ty, g_j, L.g_u[ar, j])
            c = torch.where(ty, c, torch.ones_like(c))
        return L.g_u.index_put((ar, j), g_j), c

    @staticmethod
    def _draw(q: torch.Tensor, unif: torch.Tensor) -> torch.Tensor:
        """Index drawn from the weights q [b, s] with the uniforms unif [b] (inverse CDF)."""
        cdf = q.cumsum(dim=1)
        j = torch.searchsorted(cdf, (unif.to(q.dtype) * cdf[:, -1]).unsqueeze(1)).squeeze(1)
        return j.clamp(max=q.shape[1] - 1)

    @staticmethod
    def _kick_of(A_tab, Cb, sizes, p, e, ty) -> torch.Tensor:
        """C7: k [..., K M] for arrivals of type e with pooled marks p [..., K] at the left limit."""
        return ((A_tab[e] - p @ A_tab) + (Cb[e] - p @ Cb) * sizes) * ty.unsqueeze(-1).to(sizes.dtype)

    @staticmethod
    def _pulse_consts(k: torch.Tensor, S: torch.Tensor):
        """The drive pulse of a kick k [b, K, M] (mimic6_v4): k S, rho = cos(theta) =
        1 / sqrt(1 + k^T S k), sigma = (1 - rho) / k^T S k = rho^2 / (1 + rho), and k^T S k."""
        kS = k @ S
        k2 = (k * kS).sum(dim=(-1, -2))
        rho = torch.rsqrt(1.0 + k2)
        return kS, rho, rho * rho / (1.0 + rho), k2

    @staticmethod
    def pulse_states(g: torch.Tensor, psi: torch.Tensor, k: torch.Tensor, S: torch.Tensor):
        """The drive pulse on states (g [b, s], psi [b, s, K, M]) for kicks k [b, K, M]: the
        rotation by theta = arctan |k|_S in the plane of the ground level and the direction k,
        g' = rho (g - a), psi' = psi + k (rho g - sigma a), a = <k, psi>_S.  Not in place."""
        kS, rho, sig, _ = Mimic6ExactDecoder._pulse_consts(k, S)
        a = torch.einsum("bscm,bcm->bs", psi, kS.to(psi.dtype)).to(g.dtype)
        coef = rho.unsqueeze(1) * g - sig.unsqueeze(1) * a
        return rho.unsqueeze(1) * (g - a), psi + coef.to(psi.dtype).unsqueeze(-1).unsqueeze(-1) * k.to(psi.dtype).unsqueeze(1)

    @staticmethod
    def _stored_of(g, n2, g_inf) -> torch.Tensor:
        """C8 of every emitter: log( n / g_inf^2 )."""
        return torch.log(n2 / torch.maximum(g_inf * g_inf, (STORED_FLOOR ** 2) * n2))

    def _objective(self, L, R, lam, u, e, ty, C_B, s, obj) -> torch.Tensor:
        """Minus the log-likelihood terms of one arrival, per lane [b]."""
        ar = torch.arange(e.shape[0], device=e.device)
        tyf = ty.to(lam.dtype)
        cnt = torch.ones_like(tyf) if obj.count_untyped else tyf
        comp = (L.comp.sum(dim=1) + s * C_B * u) * float(getattr(obj, "w", 1.0))
        log_lam = torch.log(lam)
        return (obj.tw * (comp - cnt * log_lam) + obj.sw * tyf * (log_lam - torch.log(R[ar, e]))), comp

    # ------------------------------------------------------------- the sweeps
    @torch.no_grad()
    def _forward(self, g, psi, F, u, types, typed, sizes, AC, C, unif, labels, keep: bool,
                 grid: Optional[torch.Tensor] = None):
        """One lane group, arrival by arrival, without gradients.  psi is updated in place.

        F: the factors of every gap in psi's precision (d [b, N, M], W2 [b, N, M, 2], Q [b, N,
        M, M], S [M, M]); AC [K, 2 K M]: the tables a | c side by side.  Returns R [b, N, K]
        (pooled type rates at the left limits), comp [b, N], the drawn emitters [b, N], the
        final (g, psi), and with keep what the backward sweep needs: the states saved every
        `ckpt` arrivals, g before every arrival, the click factors and the kicks.

        Diagnostics (collect_stats): the sums over arrivals from the window's rates and
        compensators; those that need the Gram matrix of every emitter at every
        `stats_every`-th arrival."""
        b, s = g.shape
        N = types.shape[1]
        K, M, nf = self.K, self.M, self.n
        w, ed = g.dtype, psi.dtype
        ar = torch.arange(b, device=g.device)
        R_l, comp_l, lab_l, lq_l, edt_l = [], [], [], [], []
        ck, g_hist, c_hist, k_hist, a_hist = [], [], [], [], []
        pulse = bool(self.pulse)
        stats = self.collect_stats
        every = max(1, int(self.stats_every))
        acc: Dict[str, torch.Tensor] = {}
        gfac = self._grid_factors(grid, C) if grid is not None else None
        bE = C.b.to(ed)
        all_typed = bool(typed.all())
        tyw = typed.to(w)

        def add(part):
            for name, v in part.items():
                acc[name] = v if name not in acc else acc[name] + v

        for n in range(N):
            if keep:
                if n % self.ckpt == 0:
                    ck.append(psi.clone())
                g_hist.append(g)
            full = stats and n % every == 0
            if full or grid is not None:                     # the aggregates of the state this gap starts from
                G = self._gram(psi, w)
                bq = torch.einsum("bscm,c->bsm", psi, bE).to(w)
            if grid is not None:
                edt_l.append(self._expected_gap(g, G, bq, gfac, grid, C, s))
            A, At, E0, mdE, _, _ = self._products(psi, F.W2[:, n], F.S, F.Q[:, n], w)
            L = self._left(g, E0, mdE, A, At, C.b, C.b2)
            R = L.r.sum(dim=1)
            p = R / R.sum(dim=-1, keepdim=True)
            e = types[:, n]
            ty = None if all_typed else typed[:, n]
            j = labels[:, n] if labels is not None else self._draw(L.r[ar, :, e], unif[:, n])
            g_new, c = self._click(L, C.b, C.b2, e, ty, j)
            X = AC[e] - p @ AC
            k = torch.addcmul(X[:, :nf], X[:, nf:], sizes[:, n])                 # C7
            if ty is not None:
                k = k * tyw[:, n].unsqueeze(-1)
            k = k.reshape(b, K, M)
            comp_i = L.comp.sum(dim=1)
            if labels is not None:
                lq_l.append(torch.log(L.r[ar, j, e] / R[ar, e]) * tyw[:, n])
            if full:
                dn = F.d[:, n].to(w)
                tf = tyw[:, n]
                g_inf_left = L.g_u - (bq * (dn * C.q).unsqueeze(1)).sum(dim=-1)
                st_left = self._stored_of(L.g_u, L.n2, g_inf_left)
                exc = L.E_u / L.n2
                q = L.r[ar, :, e] / R[ar, e].unsqueeze(1)
                g_inf_j = g_new[ar, j] - c * (bq[ar, j] * dn * C.q).sum(dim=-1)
                st_click = self._stored_of(g_new[ar, j], torch.ones_like(c), g_inf_j) - st_left[ar, j]
                mem = (torch.diagonal(G, dim1=-2, dim2=-1) * (dn * dn).unsqueeze(1) / L.n2.unsqueeze(-1)).mean(dim=1).sum(dim=0)
            psi.mul_(F.d[:, n].view(b, 1, 1, M))
            psi[ar, j] = psi[ar, j] * c.to(ed).view(b, 1, 1)
            if pulse:                                        # the kick as a drive pulse (a rotation)
                kS, rho, sig, k2 = self._pulse_consts(k, C.S)
                a = (psi.reshape(b, s, nf) @ kS.to(ed).reshape(b, nf, 1)).squeeze(-1).to(w)     # <k, psi_i>_S
                psi.addcmul_((rho.unsqueeze(1) * g_new - sig.unsqueeze(1) * a).to(ed).view(b, s, 1, 1),
                             k.to(ed).view(b, 1, K, M))
                g = rho.unsqueeze(1) * (g_new - a)
            else:
                psi.addcmul_(g_new.to(ed).view(b, s, 1, 1), k.to(ed).view(b, 1, K, M))
                g = g_new
            if full:
                if pulse:
                    add({"pulse_sin2": (k2 / (1.0 + k2)).sum()})
                G2 = self._gram(psi, w)
                bq2 = torch.einsum("bscm,c->bsm", psi, bE).to(w)
                n2r = g * g + torch.einsum("bsmn,mn->bs", G2, C.S).clamp(min=0.0)
                st_right = self._stored_of(g, n2r, g - (bq2 * C.q).sum(dim=-1))
                add({"n_sub": torch.tensor(float(b), device=g.device, dtype=w), "n_sub_typed": tf.sum(),
                     "stored_click": (st_click * tf).sum(), "stored_all": (st_right - st_left).sum(),
                     "excitation": exc.mean(dim=1).sum(), "clicked_excitation": (exc[ar, j] * tf).sum(),
                     "clicked_after": ((c * c * L.E_u[ar, j]) * tf).sum(),
                     "participation": ((1.0 / (q * q).sum(dim=1) / s) * tf).sum(),
                     "memory_energy": mem, "kick_sq": (k * k).sum(dim=(0, 1))})
            R_l.append(R); comp_l.append(comp_i); lab_l.append(j)
            if keep:
                c_hist.append(c)
                k_hist.append(k)
                if pulse:
                    a_hist.append(a)
        wt = float(getattr(C, "w", 1.0))                                         # the weight of a stored emitter
        R_all = torch.stack(R_l, dim=1)
        field = torch.stack(comp_l, dim=1)                                       # -log of the norm ratios, summed over emitters
        if wt != 1.0:
            R_all, field = R_all * wt, field * wt
        if stats:
            lam = R_all.sum(dim=-1)
            add({"time": u.sum(), "n_arrivals": torch.tensor(float(b * N), device=g.device, dtype=w),
                 "n_typed": tyw.sum(), "field_comp": field.sum(),
                 "sum_dark_share": (wt * s * C.B / lam).sum(), "sum_log_rate": torch.log(lam).sum(),
                 "clicks": torch.zeros(K, device=g.device, dtype=w).index_add_(0, types.reshape(-1), tyw.reshape(-1))})
            self._add(acc)
        out = SimpleNamespace(R=R_all, comp=field + wt * s * C.B * u, labels=torch.stack(lab_l, dim=1),
                              g=g, psi=psi, e_dt=torch.stack(edt_l, dim=1) if grid is not None else None,
                              logq=torch.stack(lq_l, dim=1).sum(dim=1) if lq_l else g.new_zeros(b))
        if keep:
            g_hist.append(g)
            out.ck, out.g_hist, out.c_hist, out.k_hist, out.a_hist = ck, g_hist, c_hist, k_hist, a_hist
        return out

    def _small_step(self, g, E0, mdE, A, At, beta, u, e, ty, j, obj, s, mu_g_next=None, cbar=None):
        """The per-emitter graph of one arrival with gradients on (g, E0, mdE, A, At, beta): the
        objective of the arrival plus the pairing of the outgoing (g, c) with their adjoints.
        Returns (the six gradients), g_new, c."""
        leaves = [x.detach().requires_grad_(True) for x in (g, E0, mdE, A, At, beta)]
        g, E0, mdE, A, At, beta = leaves
        with torch.enable_grad():
            b2 = beta * beta
            L = self._left(g, E0, mdE, A, At, beta, b2)
            R = L.r.sum(dim=1)
            lam = R.sum(dim=-1)
            loss, _ = self._objective(L, R, lam, u, e, ty, b2.sum(), s, obj)
            total = loss.sum()
            g_new = c = None
            if mu_g_next is not None:
                g_new, c = self._click(L, beta, b2, e, ty, j)
                total = total + (mu_g_next * g_new).sum() + (cbar * c).sum()
            grads = torch.autograd.grad(total, leaves, allow_unused=True)
        grads = [torch.zeros_like(x) if gr is None else gr for gr, x in zip(grads, leaves)]
        return grads, (None if g_new is None else g_new.detach()), (None if c is None else c.detach())

    @torch.no_grad()
    def _backward(self, fw, F, u, types, typed, C, beta, obj, mu_g, mu_psi):
        """Adjoint sweep of one lane group.  (mu_g, mu_psi): adjoints of the final state (from
        the target gap).  Returns d objective / d kicks [b, N, K, M] and / d beta [K]."""
        b, s = mu_g.shape
        N = types.shape[1]
        K, M = self.K, self.M
        w, ed = mu_g.dtype, mu_psi.dtype
        ar = torch.arange(b, device=mu_g.device)
        adj_k = mu_g.new_zeros(b, N, K, M)
        adj_b = torch.zeros_like(beta)
        pulse = bool(self.pulse)
        for start in range(((N - 1) // self.ckpt) * self.ckpt, -1, -self.ckpt):
            stop = min(start + self.ckpt, N)
            before = [fw.ck[start // self.ckpt]]                       # psi before arrivals start .. stop - 1
            for n in range(start, stop - 1):
                x = before[-1] * F.d[:, n].view(b, 1, 1, M)
                jn = fw.labels[:, n]
                x[ar, jn] = x[ar, jn] * fw.c_hist[n].to(ed).view(b, 1, 1)
                coef = fw.g_hist[n + 1]
                if pulse:                                              # rho g_c - sigma a = g' + (rho - sigma) a
                    _, rho, sig, _ = self._pulse_consts(fw.k_hist[n], C.S)
                    coef = coef + (rho - sig).unsqueeze(1) * fw.a_hist[n]
                x.addcmul_(coef.to(ed).view(b, s, 1, 1), fw.k_hist[n].to(ed).view(b, 1, K, M))
                before.append(x)
            for n in range(stop - 1, start - 1, -1):
                psi = before.pop()
                dn = F.d[:, n]
                jn, e, ty, k = fw.labels[:, n], types[:, n], typed[:, n], fw.k_hist[n]
                A, At, E0, mdE, Ts, Tq = self._products(psi, F.W2[:, n], F.S, F.Q[:, n], w)
                m = torch.einsum("bscm,bcm->bs", mu_psi, k.to(ed)).to(w)                       # d / d g_new through the kick
                if pulse:
                    # g' = rho (g_c - a), psi' = psi_c + (rho g_c - sigma a) k, a = <k, psi_c>_S
                    kS, rho, sig, _ = self._pulse_consts(k, C.S)
                    a = fw.a_hist[n]
                    mu_a = -(rho.unsqueeze(1) * mu_g + sig.unsqueeze(1) * m)
                    mu_psi.addcmul_(mu_a.to(ed).view(b, s, 1, 1), kS.to(ed).view(b, 1, K, M))   # now the adjoint of psi_c
                    mu_gc = rho.unsqueeze(1) * (mu_g + m)
                else:
                    mu_gc = mu_g + m
                cbar = (mu_psi[ar, jn] * (psi[ar, jn] * dn.view(b, 1, M))).sum(dim=(-1, -2), dtype=w)
                grads, g_new, c = self._small_step(fw.g_hist[n], E0, mdE, A, At, beta, u[:, n], e, ty, jn, obj, s,
                                                   mu_g_next=mu_gc, cbar=cbar)
                if pulse:
                    coef = rho.unsqueeze(1) * g_new - sig.unsqueeze(1) * a
                    # through psi' = psi_c + coef k (mu_psi holds mu_psi' + mu_a k S)
                    direct = torch.einsum("bs,bscm->bcm", coef.to(ed), mu_psi).to(w) \
                        - (coef * mu_a).sum(dim=1).view(b, 1, 1) * kS
                    # through a: d a_i / d k = psi_c,i S, psi_c,i = c_i d psi_i
                    wgt = mu_a.index_put((ar, jn), mu_a[ar, jn] * c)
                    via_a = (torch.einsum("bs,bscm->bcm", wgt.to(ed), psi).to(w) * dn.to(w).view(b, 1, M)) @ C.S
                    # through rho and sigma, functions of k^T S k
                    mu_rho = (mu_g * (g_new - a) + m * g_new).sum(dim=1)
                    mu_sig = -(m * a).sum(dim=1)
                    drho = -0.5 * rho ** 3
                    dsig = rho * (2.0 + rho) / (1.0 + rho) ** 2 * drho
                    adj_k[:, n] = direct + via_a + (2.0 * (mu_rho * drho + mu_sig * dsig)).view(b, 1, 1) * kS
                else:
                    adj_k[:, n] = torch.einsum("bs,bscm->bcm", g_new.to(ed), mu_psi).to(w)
                # psi_c = c d psi, and the products of psi
                mu_psi.mul_(dn.view(b, 1, 1, M))
                mu_psi[ar, jn] = mu_psi[ar, jn] * c.to(ed).view(b, 1, 1)
                self._unproducts(mu_psi, Ts, Tq, F.W2[:, n], grads[3], grads[4], grads[1], grads[2])
                mu_g = grads[0]
                adj_b += grads[5]
        return adj_k, adj_b

    def _lane_group(self, s: int, N: int, ed: torch.dtype) -> int:
        """Lanes swept together: the saved states of the backward sweep stay within state_bytes."""
        per_state = s * self.n * (4 if ed == torch.float32 else 8)
        states = (N + self.ckpt - 1) // self.ckpt + self.ckpt + 10         # saved, rebuilt, and the products
        return max(1, int(self.state_bytes // max(per_state * states, 1)))

    # ------------------------------------------------------------- a window
    def window_terms(self, marks, gaps, old_states=None, target_gap=None, target_marks=None,
                     objective: Optional[Dict[str, float]] = None, labels: Optional[torch.Tensor] = None,
                     valid: Optional[torch.Tensor] = None, grid: Optional[torch.Tensor] = None,
                     emitters: Optional[int] = None):
        """Everything a window of N observed arrivals gives.

        marks [B, N, K], gaps [B, N] (snapped to the clock tick); old_states as carried, or
        None for a cold start with `emitters` emitters (default: the trained count).
        target_gap [B] / target_marks [B, K]: the arrival after the window, scored from the
        final state, which it does not change.  labels [B, N] fixes the clicked emitters.
        valid [B, N]: the carried backbone state is the one after the last valid row (rows
        after it must be empty rows with gap 0, which leave the ensemble as it is).  grid
        [G]: also E[gap] of every arrival from the survival curve on this grid of times.

        Returns a namespace: rates [B, N, K] and comp [B, N] (values), carry [B, D] float32,
        labels, logq [B] (log probability of the path of clicked emitters given the record),
        target_rates / target_comp, nll [B] with its parts, and `surrogate`: a scalar of
        value 0 whose gradient is that of sum_lanes nll (when gradients are on).
        """
        B, N, K = marks.shape
        M = self.M
        dev = marks.device
        w, ed = self._wide(dev), self._ens_dtype(dev)
        if self.learn_gain and self.training:
            self.recount()                                   # N = round(s) before every training window
        obj = SimpleNamespace(tw=1.0, sw=1.0, count_untyped=bool(self.count_untyped))
        obj.__dict__.update(objective or {})
        base_old, flat = self._unpack_old(old_states)
        pd = self.init_state.dtype                                      # the precision of the backbone
        u = gaps.reshape(B, N).to(w).clamp(min=0.0)
        ts = torch.cumsum(gaps.reshape(B, N).clamp_min(0.0), dim=1).to(pd)
        right_b, left_b = SS2P2SetDecoder.get_states_and_event_left_states(
            self, marks.to(pd), ts, old_states=None if base_old is None else base_old.to(pd))
        sizes_live = self._kick_sizes(left_b).to(w)                              # [B, N, K M]
        with full_precision_products():                      # the backbone above keeps the run's setting
            return self._window_rest(marks, u, flat, right_b, left_b, sizes_live, obj, target_gap, target_marks,
                                     labels, valid, grid, emitters)

    def _window_rest(self, marks, u, flat, right_b, left_b, sizes_live, obj, target_gap, target_marks,
                     labels, valid, grid, emitters):
        """window_terms after the backbone: the ensemble over the window."""
        B, N, K = marks.shape
        M = self.M
        dev = marks.device
        w, ed = self._wide(dev), self._ens_dtype(dev)
        grad = torch.is_grad_enabled()
        C = self._consts(w, dev)
        wt = float(C.w)                                      # the weight of a stored emitter: rates and compensators
        obj.w = wt
        Cd = SimpleNamespace(om=C.om.detach(), sg=C.sg.detach(), q=C.q.detach(), S=C.S, b=C.b.detach(),
                             b2=C.b2.detach(), B=C.B.detach(), w=wt)
        A_live, Cb_live = self.amplitudes().to(w), self.network_table().to(w)
        mf = marks.float()
        typed = mf.sum(dim=-1) > 0
        types = mf.argmax(dim=-1)
        if flat is None:
            g0, psi0 = self.cold_ensemble(B, int(emitters or self.emitters), dev)
        else:
            g0, psi0 = self.ensemble_from_flat(flat)
            if self.learn_gain and self.training and g0.shape[1] != self.emitters:
                # the gain moved since this state was carried: the ensemble with the present count
                g0, psi0 = self.resize_ensemble(g0, psi0, self.emitters)
        s = g0.shape[1]
        fac = self._factors(u, Cd)
        Fe = SimpleNamespace(d=fac.d.to(ed), W2=fac.W2.to(ed), Q=fac.Q.to(ed), S=Cd.S.to(ed))     # in psi's precision
        AC = torch.cat([A_live.detach(), Cb_live.detach()], dim=1)               # the tables a | c, [K, 2 K M]
        unif = None
        if labels is None:
            unif = torch.rand(B, N, device=dev, dtype=torch.float64 if dev.type != "mps" else torch.float32,
                              generator=self._label_gen)
        has_t = target_gap is not None
        if has_t:
            ut = target_gap.reshape(B).to(w).clamp(min=0.0)
            fac_t = self._factors(ut, Cd)
            Ft = SimpleNamespace(W2=fac_t.W2.to(ed), Q=fac_t.Q.to(ed))
            tmf = target_marks.float()
            ty_t, e_t = tmf.sum(dim=-1) > 0, tmf.argmax(dim=-1)
        group = B if not grad else min(B, self._lane_group(s, N, ed))
        R_parts, comp_parts, lab_parts, g_parts, psi_parts, edt_parts, lq_parts = [], [], [], [], [], [], []
        tR_parts, tcomp_parts, adjk_parts = [], [], []
        adj_b = torch.zeros_like(Cd.b)
        nll_t = u.new_zeros(B)
        for lo in range(0, B, group):
            sl = slice(lo, min(lo + group, B))
            Fs = SimpleNamespace(d=Fe.d[sl], W2=Fe.W2[sl], Q=Fe.Q[sl], S=Fe.S)
            fw = self._forward(g0[sl], psi0[sl], Fs, u[sl], types[sl], typed[sl], sizes_live.detach()[sl], AC, Cd,
                               None if unif is None else unif[sl], None if labels is None else labels[sl],
                               keep=grad, grid=grid)
            R_parts.append(fw.R); comp_parts.append(fw.comp); lab_parts.append(fw.labels)
            g_parts.append(fw.g); psi_parts.append(fw.psi); lq_parts.append(fw.logq)
            if grid is not None:
                edt_parts.append(fw.e_dt)
            mu_g = torch.zeros_like(fw.g)
            mu_psi = torch.zeros_like(fw.psi) if grad else None
            if has_t:
                obj_t = SimpleNamespace(tw=obj.tw, sw=obj.sw, count_untyped=True, w=wt)
                A, At, E0, mdE, Ts, Tq = self._products(fw.psi, Ft.W2[sl], Fe.S, Ft.Q[sl], w)
                with torch.no_grad():
                    Lt = self._left(fw.g, E0, mdE, A, At, Cd.b, Cd.b2)
                    Rt = Lt.r.sum(dim=1) * wt
                    lt, ct = self._objective(Lt, Rt, Rt.sum(dim=-1), ut[sl], e_t[sl], ty_t[sl], Cd.B, s, obj_t)
                nll_t[sl] = lt
                tR_parts.append(Rt); tcomp_parts.append(ct)
                if grad:
                    grads, _, _ = self._small_step(fw.g, E0, mdE, A, At, Cd.b, ut[sl], e_t[sl], ty_t[sl], None, obj_t, s)
                    with torch.no_grad():
                        mu_g = grads[0]
                        self._unproducts(mu_psi, Ts, Tq, Ft.W2[sl], grads[3], grads[4], grads[1], grads[2])
                        adj_b += grads[5]
                del Ts, Tq
            if grad:
                ak, ab = self._backward(fw, Fs, u[sl], types[sl], typed[sl], Cd, Cd.b, obj, mu_g, mu_psi)
                adjk_parts.append(ak)
                adj_b += ab
                del fw.ck, fw.g_hist, fw.c_hist, fw.k_hist, fw.a_hist, mu_psi
        R, comp, lab = torch.cat(R_parts), torch.cat(comp_parts), torch.cat(lab_parts)
        g_fin, psi_fin = torch.cat(g_parts), torch.cat(psi_parts)
        lam = R.sum(dim=-1)
        tyf = typed.to(w)
        cnt = torch.ones_like(tyf) if obj.count_untyped else tyf
        log_lam = torch.log(lam)
        log_mark = torch.log(R.gather(-1, types.unsqueeze(-1)).squeeze(-1)) - log_lam
        out = SimpleNamespace(rates=R, comp=comp, labels=lab, emitters=s, left_b=left_b.detach(),
                              log_time=(cnt * log_lam).sum(dim=1), survival=comp.sum(dim=1),
                              log_mark=(tyf * log_mark).sum(dim=1))
        out.nll = obj.tw * (out.survival - out.log_time) - obj.sw * out.log_mark
        out.logq = torch.cat(lq_parts)          # log probability of the drawn path of emitters given the record
        self._last_labels = lab
        if has_t:
            out.target_rates, out.target_comp = torch.cat(tR_parts), torch.cat(tcomp_parts)
            out.nll = out.nll + nll_t
            tl = out.target_rates.sum(dim=-1)
            out.target_log_time = torch.log(tl)
            out.target_log_mark = ty_t.to(w) * (torch.log(out.target_rates.gather(-1, e_t.unsqueeze(-1)).squeeze(-1))
                                                - out.target_log_time)
        if grid is not None:
            out.e_dt = torch.cat(edt_parts)
        with torch.no_grad():
            if valid is None:
                last_b = right_b[:, -1]
            else:
                last = valid.long().cumsum(dim=1).argmax(dim=1) + valid.any(dim=1).long()
                last_b = right_b.gather(1, last.view(-1, 1, 1).expand(-1, 1, right_b.shape[-1])).squeeze(1)
            out.carry = torch.cat([last_b.detach().float(), self.ensemble_to_flat(g_fin, psi_fin, Cd)], dim=1)
        out.surrogate = None
        if grad:
            p = (R / lam.unsqueeze(-1)).detach()
            k_live = self._kick_of(A_live, Cb_live, sizes_live, p, types, typed).reshape(B, N, K, M)
            sur = (torch.cat(adjk_parts) * k_live).sum() + (adj_b * C.b).sum()
            if self.learn_gain:
                # the weight s / N multiplies every rate and every compensator, N is a count:
                # d nll / d log s = tw (compensator - arrivals counted in log lambda)
                excess = out.survival - cnt.sum(dim=1)
                if has_t:
                    excess = excess + out.target_comp - 1.0
                sur = sur + obj.tw * excess.sum() * self.log_gain.to(w)
            out.surrogate = sur - sur.detach()
        return out

    # ------------------------------------------------------------- between arrivals, from the aggregates
    def aggregates(self, g: torch.Tensor, psi: torch.Tensor, C: SimpleNamespace) -> SimpleNamespace:
        """What the total rate of every emitter needs between arrivals: G, beta^T psi, g, in the
        forms the rate, the compensator and the bound read (all [b, s, ...], wide)."""
        w = g.dtype
        with full_precision_products():
            G = self._gram(psi, w)
            bq = torch.einsum("bscm,c->bsm", psi, C.b.to(psi.dtype)).to(w)
        GA = (G * (C.sg.unsqueeze(0) * C.sg.unsqueeze(1))).flatten(-2)             # terms of sum_c A_c^2
        GS = (G * C.S).flatten(-2)                                                 # terms of E
        cr, v = bq * C.sg, bq * C.q
        return SimpleNamespace(g=g, G=G, GA=GA, GS=GS, cr=cr, v=v, n0=g * g + GS.sum(dim=-1).clamp(min=0.0),
                               GA_pos=GA.clamp(min=0.0), GA_neg=GA.clamp(max=0.0),
                               cr_pos=cr.clamp(min=0.0), cr_neg=cr.clamp(max=0.0),
                               v_pos=v.clamp(min=0.0), v_neg=v.clamp(max=0.0))

    @staticmethod
    def take(ag: SimpleNamespace, rows: torch.Tensor) -> SimpleNamespace:
        """The aggregates of the lanes `rows`."""
        return SimpleNamespace(**{k: v[rows] for k, v in ag.__dict__.items()})

    @staticmethod
    def stored_total(g, n2, g_inf) -> torch.Tensor:
        """C8 summed over the emitters of every lane -> [b]."""
        return Mimic6ExactDecoder._stored_of(g, n2, g_inf).sum(dim=1)

    @staticmethod
    def resize_ensemble(g: torch.Tensor, psi: torch.Tensor, s: int):
        """The ensemble with s emitters: a random subset of the emitters it has, or all of them
        and random copies.  (A rollout at kappa runs round(kappa s) emitters; its burn-in lets
        the copies part.)"""
        b, cur = g.shape
        if s == cur:
            return g, psi
        if s < cur:
            idx = torch.rand(b, cur, device=g.device).argsort(dim=1)[:, :s]
        else:
            idx = torch.cat([torch.arange(cur, device=g.device).expand(b, -1),
                             torch.randint(0, cur, (b, s - cur), device=g.device)], dim=1)
        return g.gather(1, idx), psi.gather(1, idx.view(b, s, 1, 1).expand(-1, -1, psi.shape[2], psi.shape[3]))

    @staticmethod
    def _pair_decay(t: torch.Tensor, C: SimpleNamespace):
        """e [m, J, M] = exp(-omega t), e2 [m, J, M M] = exp(-(omega_m + omega_n) t) for t [m, J]."""
        e = torch.exp(-(t.unsqueeze(-1) * C.om))
        return e, (e.unsqueeze(-1) * e.unsqueeze(-2)).flatten(-2)

    def total_rate(self, ag: SimpleNamespace, t: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """The pooled rate at elapsed times t [m, J] after the states behind `ag` -> [m, J]."""
        e, e2 = self._pair_decay(t, C)
        a2 = ag.GA @ e2.transpose(1, 2)                                            # [m, s, J]
        E = (ag.GS @ e2.transpose(1, 2)).clamp(min=0.0)
        cross = ag.cr @ e.transpose(1, 2)
        g = ag.g.unsqueeze(-1) - ag.v @ (1.0 - e).transpose(1, 2)
        n2 = (g * g + E).clamp(min=1e-300)
        return float(getattr(C, "w", 1.0)) * ((a2 + 2.0 * g * cross + C.B * (g * g + E)).clamp(min=0.0) / n2
                                              + RATE_FLOOR * self.K).sum(dim=1)

    def compensator_at(self, ag: SimpleNamespace, t: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """X3 at elapsed times t [m, J] -> [m, J]."""
        e = t.unsqueeze(-1) * C.om
        lost = -torch.expm1(-e)                                                    # [m, J, M]
        pair = (C.om.unsqueeze(0) + C.om.unsqueeze(1)).flatten()
        em2 = torch.expm1(-(t.unsqueeze(-1) * pair))                               # [m, J, M M]
        D = ag.v @ lost.transpose(1, 2)                                            # [m, s, J]
        dE = ag.GS @ em2.transpose(1, 2)
        delta = (-2.0 * ag.g.unsqueeze(-1) * D + D * D + dE) / ag.n0.unsqueeze(-1)
        return float(getattr(C, "w", 1.0)) * (-torch.log1p(delta.clamp(min=-1.0 + 1e-300)).sum(dim=1)
                                              + ag.g.shape[1] * C.B * t)

    def rate_bound(self, ag: SimpleNamespace, t0: torch.Tensor, h: torch.Tensor, C: SimpleNamespace) -> torch.Tensor:
        """An upper bound of the pooled rate over the elapsed times [t0, t0 + h], t0 [m], h [m, J]
        -> [m, J].  Every decaying term of sum_c A_c^2, of sum_c beta_c A_c and of the drift of
        g lies between its value at t0 and at t0 + h; E falls.  The bound is the sum over the
        emitters of the largest value of X1 over that box, and tends to the rate as h -> 0."""
        e0, e20 = self._pair_decay(t0.unsqueeze(1), C)                             # [m, 1, .]
        e1, e21 = self._pair_decay(t0.unsqueeze(1) + h, C)                         # [m, J, .]
        T = lambda x: x.transpose(1, 2)
        a2 = ag.GA_pos @ T(e20) + ag.GA_neg @ T(e21)                               # [m, s, J]
        c_hi = ag.cr_pos @ T(e0) + ag.cr_neg @ T(e1)
        c_lo = ag.cr_pos @ T(e1) + ag.cr_neg @ T(e0)
        g_hi = ag.g.unsqueeze(-1) - (ag.v_pos @ T(1.0 - e0) + ag.v_neg @ T(1.0 - e1))
        g_lo = ag.g.unsqueeze(-1) - (ag.v_pos @ T(1.0 - e1) + ag.v_neg @ T(1.0 - e0))
        gc = torch.maximum(torch.maximum(g_lo * c_lo, g_lo * c_hi), torch.maximum(g_hi * c_lo, g_hi * c_hi))
        g2_hi = torch.maximum(g_lo * g_lo, g_hi * g_hi)
        g2_lo = torch.where((g_lo <= 0) & (g_hi >= 0), torch.zeros_like(g_lo), torch.minimum(g_lo * g_lo, g_hi * g_hi))
        E_hi = (ag.GS @ T(e20)).clamp(min=0.0)
        E_lo = (ag.GS @ T(e21)).clamp(min=0.0)
        num = (a2 + 2.0 * gc + C.B * g2_hi).clamp(min=0.0) + C.B * E_hi
        return float(getattr(C, "w", 1.0)) * (num / (g2_lo + E_lo).clamp(min=1e-300) + RATE_FLOOR * self.K).sum(dim=1)

    @torch.no_grad()
    def thinning_window(self, ag: SimpleNamespace, t0: torch.Tensor, C: SimpleNamespace,
                        eta: float = 2.0, levels: int = 6):
        """A window length h [m] after the elapsed times t0 [m] and a bound of the pooled rate
        on [t0, t0 + h] ([m]): the longest of eta / rate * 4^-j, j < levels, whose bound expects
        at most 2 eta proposals; if none does, the shortest one cut to that many proposals."""
        lam0 = self.total_rate(ag, t0.unsqueeze(1), C).squeeze(1)
        hs = (float(eta) / lam0).unsqueeze(1) * (0.25 ** torch.arange(int(levels), device=t0.device, dtype=t0.dtype))
        bd = self.rate_bound(ag, t0, hs, C)
        cap = 2.0 * float(eta)
        ok = bd * hs <= cap
        idx = torch.where(ok.any(dim=1), ok.to(torch.uint8).argmax(dim=1),
                          torch.full_like(ok[:, 0], int(levels) - 1, dtype=torch.long)).unsqueeze(1)
        h, m_b = hs.gather(1, idx).squeeze(1), bd.gather(1, idx).squeeze(1)
        return torch.minimum(h, cap / m_b), m_b

    def _grid_factors(self, grid: torch.Tensor, C: SimpleNamespace) -> SimpleNamespace:
        return SimpleNamespace(widths=grid[1:] - grid[:-1])

    def _expected_gap(self, g, G, bq, gfac, grid, C, s) -> torch.Tensor:
        """E[gap] = int_0^inf exp(-X3(u)) du after the states (g, G, bq) -> [b]: trapezoid on the
        grid, the tail beyond its end as S / rate there (as the evaluator does for mimic6)."""
        ag = SimpleNamespace(g=g, GS=(G * C.S).flatten(-2), v=bq * C.q, cr=bq * C.sg,
                             GA=(G * (C.sg.unsqueeze(0) * C.sg.unsqueeze(1))).flatten(-2))
        ag.n0 = g * g + ag.GS.sum(dim=-1).clamp(min=0.0)
        t = grid.unsqueeze(0).expand(g.shape[0], -1)
        surv = torch.exp(-self.compensator_at(ag, t, C))
        lam_end = self.total_rate(ag, t[:, -1:], C).squeeze(1)
        e = 0.5 * grid[0] * (1.0 + surv[:, 0]) + (0.5 * (surv[:, 1:] + surv[:, :-1]) * gfac.widths).sum(dim=-1)
        return e + surv[:, -1] / lam_end

    # ------------------------------------------------------------- one drawn arrival (the sampler)
    @torch.no_grad()
    def left_at(self, g, psi, u, C) -> SimpleNamespace:
        """The left limit of every emitter at elapsed times u [b] after the right state (g, psi)."""
        f = self._factors(u, C)
        ed = psi.dtype
        with full_precision_products():
            A, At, E0, mdE, _, _ = self._products(psi, f.W2.to(ed), C.S.to(ed), f.Q.to(ed), g.dtype)
        L = self._left(g, E0, mdE, A, At, C.b, C.b2)
        L.d = f.d
        return L

    @torch.no_grad()
    def arrive(self, psi, L, e, hit, j, k, C):
        """X4 and X5 for rows with hit True (psi in place; the other rows are left as they
        are).  Returns the new g [b, s]."""
        b, s = L.g_u.shape
        ed = psi.dtype
        ar = torch.arange(b, device=psi.device)
        g_new, c = self._click(L, C.b, C.b2, e, hit, j)
        d = torch.where(hit.unsqueeze(-1), L.d, torch.ones_like(L.d))
        psi.mul_(d.to(ed).view(b, 1, 1, self.M))
        psi[ar, j] = psi[ar, j] * c.to(ed).view(b, 1, 1)
        kk = (k * hit.unsqueeze(-1).to(k.dtype)).reshape(b, 1, self.K, self.M)
        if self.pulse:                                       # the kick as a drive pulse (rows without a hit: k = 0)
            kS, rho, sig, _ = self._pulse_consts(kk.squeeze(1).to(g_new.dtype), C.S)
            with full_precision_products():
                a = (psi.reshape(b, s, self.n) @ kS.to(ed).reshape(b, self.n, 1)).squeeze(-1).to(g_new.dtype)
            psi.addcmul_((rho.unsqueeze(1) * g_new - sig.unsqueeze(1) * a).to(ed).view(b, s, 1, 1), kk.to(ed))
            return rho.unsqueeze(1) * (g_new - a)
        psi.addcmul_(g_new.to(ed).view(b, s, 1, 1), kk.to(ed))
        return g_new

    def backbone_step(self, carry_b: torch.Tensor, marks: torch.Tensor, dt: torch.Tensor):
        """One arrival through the backbone: carried columns [b, (2L-1) H] or [b, L H] ->
        (new carried columns [b, (2L-1) H], kick sizes [b, K M])."""
        L, H = self.num_layers, self.recurrent_hidden_size
        pd = self.init_state.dtype                                      # the precision of the backbone
        old = carry_b[:, : L * H].reshape(-1, L, H).to(pd)
        right_b, left_b = SS2P2SetDecoder.get_states_and_event_left_states(
            self, marks.unsqueeze(1).to(pd), dt.unsqueeze(1).to(pd), old_states=old)
        return right_b[:, -1].to(carry_b.dtype), self._kick_sizes(left_b[:, 0])

    # ------------------------------------------------------------- the interface of the packed-state decoders
    def get_states_and_event_left_states(self, marks, timestamps, old_states=None, gaps=None):
        raise NotImplementedError("mimic6_exact keeps one state per emitter and is scored through window_terms; "
                                  "this consumer reads packed per-arrival states and has no branch for it")

    def get_hidden_h(self, state_values, state_times, timestamps):
        raise NotImplementedError("mimic6_exact has no packed per-arrival states (see window_terms)")

    def hidden_from_right(self, right_states, dts):
        raise NotImplementedError("mimic6_exact has no packed per-arrival states (see window_terms)")

    def closed_gap_compensators(self, right_states, gaps, scale: float = 1.0):
        raise NotImplementedError("mimic6_exact has no packed per-arrival states (see window_terms)")

    # ------------------------------------------------------------- diagnostics
    @torch.no_grad()
    def accumulate_head_stats(self, h_left: torch.Tensor) -> None:
        """Nothing to add: the sweep collects the share of the references itself."""
        return None

    @torch.no_grad()
    def label_spread(self, marks, gaps, old_states=None, draws: int = 8) -> Dict[str, float]:
        """log w of one window under `draws` independent paths of clicked emitters: its mean,
        its standard deviation over paths, and the gap between log mean w and mean log w (the
        bias of one path as an estimate of the log-likelihood), all per arrival."""
        vals = torch.stack([-self.window_terms(marks, gaps, old_states).nll for _ in range(int(draws))])   # [P, B]
        n = marks.shape[1]
        lme = torch.logsumexp(vals, dim=0) - math.log(vals.shape[0])
        return {"draws": int(draws), "mean_log_w_per_arrival": float(vals.mean() / n),
                "std_over_paths_per_window": float(vals.std(dim=0).mean()),
                "jensen_gap_per_arrival": float((lme - vals.mean(dim=0)).mean() / n)}

    @torch.no_grad()
    def stats_summary(self) -> Dict[str, object]:
        """Diagnostics from the accumulated statistics (collect_stats = True while windows are
        scored without gradients).

        n_branch: mean change of the stored arrivals C8, summed over the emitters, at an
        arrival, split into the click of the one emitter (X4) and the kicks to all (X5); with
        the reference rate it gives the stationary rate s B / (1 - n_branch).  excitation:
        mean probability that an emitter is excited at an arrival; clicked_excitation /
        clicked_after: the same for the clicked emitter before and after its click.
        participation: 1 / (s sum_i q_i^2) for the law q of the clicked emitter (1 = every
        emitter equally likely, 1 / s = one emitter certain).  click_interval_s: mean time
        between two clicks of one emitter.  memory_energy: mean share of an emitter's norm in
        each memory at an arrival."""
        st = self._stats
        if not st or float(st.get("n_arrivals", 0.0)) <= 0:
            return {}
        n_arr, T = float(st["n_arrivals"]), float(st["time"])
        n_sub = max(float(st.get("n_sub", 0.0)), 1.0)               # arrivals at which the costly sums were taken
        n_sub_typed = max(float(st.get("n_sub_typed", 0.0)), 1.0)
        s = self.emitters
        wt = self.weight()                                          # a stored emitter stands for wt emitters
        gain = float(self.gain())
        ref_rate, ceiling = self.rate_bounds()
        n_click = wt * float(st["stored_click"]) / n_sub
        n_branch = wt * float(st["stored_all"]) / n_sub
        field = float(st["field_comp"])
        rate = n_arr / T if T > 0 else float("nan")
        return {
            "model": self.model_tag, "emitters": s, "colours": int(self.K),
            "memories": [1.0 / float(o) for o in self.omega], "modes": int(self.n),
            "gain": gain, "gain_learned": bool(self.learn_gain), "weight": wt,
            "max_emitters": int(self.max_emitters) if self.learn_gain else None,
            "dark_rate": ref_rate, "ceiling": ceiling,
            "reference_amplitude": True, "click_rule": "one emitter",
            "data_rate": rate, "click_interval_s": s / rate if rate > 0 else float("nan"),
            "n_branch": n_branch, "n_branch_click": n_click, "n_branch_jump": n_branch - n_click,
            "stationary_rate": ref_rate / (1.0 - n_branch) if n_branch < 1 else float("inf"),
            "field_share": field / (field + ref_rate * T) if T > 0 else float("nan"),
            "typed_fraction": float(st["n_typed"]) / n_arr,
            "excitation": float(st["excitation"]) / n_sub,
            "clicked_excitation": float(st["clicked_excitation"]) / n_sub_typed,
            "clicked_after": float(st["clicked_after"]) / n_sub_typed,
            "participation": float(st["participation"]) / n_sub_typed,
            "dark_share_at_events": float(st["sum_dark_share"]) / n_arr,
            "memory_energy": (st["memory_energy"] / n_sub).tolist(),
            "diagnostics_every": int(self.stats_every),
            "reference_rates": (gain * self.dark()).tolist(),
            "type_counts": st["clicks"].tolist(),
            "kick_rms": torch.sqrt(st["kick_sq"] / n_sub_typed).tolist(),
            "kick_rule": "drive pulse" if self.pulse else "added amplitude",
            # mean sin^2 of the pulse angle: the excitation one pulse gives an emitter in its ground state
            "pulse_sin2": (float(st["pulse_sin2"]) / n_sub_typed) if "pulse_sin2" in st else None,
            "eval_paths": int(self.eval_paths),
        }
