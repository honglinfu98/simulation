"""T10-T12 of the cross-check brief: the repo's exact thinning sampler
(stylized_facts.simulate_stream_thinning_exact) and calibration multiplier.
Read-only with respect to the repo.  Run from the repo root:
    PYTHONPATH=. python3 physics_spec/brief_sampler_checks.py
Takes about 10 minutes on a laptop CPU (T12 is most of it).  The vocabulary is the brief's
62 types; set BRIEF_EVENT_TYPES=68 for the 68-type one.  Results are in
physics_spec/crosscheck_report.md.
"""
import contextlib
import io
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from volume_set_mtpp.evaluation import stylized_facts as sf
from volume_set_mtpp.evaluation.world_model_diagnostics import _distribution_at_dts
from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names

DEV = torch.device("cpu")
K = int(os.environ.get("BRIEF_EVENT_TYPES", "62"))
NAMES = _fixed_bfnx_event_names(K)
SIGNS = price_direction_signs(NAMES).tolist()
MO_B, MO_A = NAMES.index("MO_b_L1"), NAMES.index("MO_a_L1")


def build(mode="full", seed=0, cap=14.0, rate=40.0, hidden=16, memories=(2.0, 20.0, 200.0)):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type="ss2p2i", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               ss2p2_wnorm_cap=cap, target_rate=rate, mark_head="categorical",
               intf_mode=mode, intf_memories=list(memories), intf_q0=0.06,
               intf_signed_fraction=0.2, intf_type_signs=SIGNS,
               quad_compensator=True, quad_nodes=8, quad_nodes_eval=32, count_untyped_arrivals=True)
    m = create_volume_set_mtpp(K, cfg, DEV, use_volume=False)
    m.eval()
    d = m.decoder
    with torch.no_grad():
        d.amp_raw.mul_(2.0)                       # a channel that is visible in the rate
        d.mark[-1].bias[MO_A] += 2.0              # net buy pressure in p: abar != 0, so centering matters
    return m


def cold(dec, n):
    init = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1), torch.zeros(n, dec.carry_extra_dim)], dim=1)
    with torch.no_grad():
        return dec.get_states_and_event_left_states(torch.zeros(n, 1, K), torch.zeros(n, 1), old_states=init)[0][:, -1]


def run(model, n, T, seed, burn_in=0.0):
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        out = sf.simulate_stream_thinning_exact(model, None, DEV, 0, n, seed=seed, duration=T,
                                                init_packed=cold(model.decoder, n), burn_in=burn_in)
    return out, dict(sf.LAST_THINNING_STATS), time.time() - t0


def hdr(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78, flush=True)


# --------------------------------------------------------------------------- T10
hdr("T10  thinning: share of proposals accepted vs mean simulated rate / ceiling")
for mode in ("full", "self"):
    model = build(mode=mode, seed=41)
    n, T = 32, 150.0
    (marks, dt, cum), st, secs = run(model, n, T, seed=3)
    n_in = int((cum <= T).sum())
    rate = n_in / (n * T)
    share = st["accept_rate"]
    pred = rate / st["lam_star"]
    se = pred / math.sqrt(max(n_in, 1))                       # Poisson-scale standard error of the count
    print(f"  mode={mode}: ceiling {st['ceiling']:.4f}  lam_star {st['lam_star']:.4f}  arrivals {n_in}  mean rate {rate:.4f}/s  "
          f"accepted share {share:.6f}  rate/ceiling {pred:.6f}  diff {share - pred:+.2e} ({(share - pred) / pred:+.2%}; "
          f"Poisson s.e. {se:.1e})  max rate/ceiling seen {st['max_rate_over_ceiling']:.6f}  [{secs:.0f}s]", flush=True)

# --------------------------------------------------------------------------- T11
hdr("T11  calibration multiplier kappa = 0.7")
model = build(mode="full", seed=41)
dec = model.decoder
n = 8
g = torch.Generator().manual_seed(5)
types = torch.randint(0, K, (n, 30), generator=g)
mk = F.one_hot(types, K).float()
dts = torch.empty(n, 30).exponential_(40.0, generator=g)
ts = dts.cumsum(1)
q = torch.rand(n, 6, generator=g) * 0.2


def snapshot():
    with torch.no_grad():
        right, left = dec.get_states_and_event_left_states(mk, ts)
        d = _distribution_at_dts(model, right, ts, q)
        J = dec._jumps(mk, left[..., :dec.recurrent_hidden_size])
        p_ev = torch.softmax(dec.mark_score(left), dim=-1)
        abar = p_ev @ dec.amplitudes()
    return d["total_intensity"].squeeze(-1), d["item_probability"], J, abar, right, dec.amplitudes().clone(), dec.omega.clone()


a = snapshot()
model._sim_rate_k = 0.7
b = snapshot()
ratio = b[0] / a[0]
print(f"  rate(kappa=0.7) / rate(kappa=1): min {float(ratio.min()):.7f} max {float(ratio.max()):.7f}")
print(f"  max|d p| {float((a[1] - b[1]).abs().max()):.1e}   max|d J| {float((a[2] - b[2]).abs().max()):.1e}   "
      f"max|d abar| {float((a[3] - b[3]).abs().max()):.1e}   max|d state [backbone|Z|D]| {float((a[4] - b[4]).abs().max()):.1e}   "
      f"max|d A| {float((a[5] - b[5]).abs().max()):.1e}   max|d omega| {float((a[6] - b[6]).abs().max()):.1e}")
(marks, dt, cum), st, secs = run(model, 32, 150.0, seed=3)
n_in = int((cum <= 150.0).sum()); rate = n_in / (32 * 150.0)
print(f"  sampler with kappa=0.7: lam_star {st['lam_star']:.4f}   0.7 * ceiling {0.7 * st['ceiling']:.4f}   "
      f"accepted share {st['accept_rate']:.6f}   rate/(0.7 ceiling) {rate / st['lam_star']:.6f}   mean rate {rate:.4f}/s   "
      f"max scaled rate / scaled ceiling {st['max_rate_over_ceiling']:.6f}  [{secs:.0f}s]", flush=True)
model._sim_rate_k = 1.0


# --------------------------------------------------------------------------- T12
def fixed_time_split(model, marks, cum, T, n, bs=256):
    """Replay the simulated streams through the decoder and read Z, D at time T."""
    dec = model.decoder; H, R = dec.recurrent_hidden_size, dec.R
    p0 = cold(dec, n)
    Zs, Ds = [], []
    with torch.no_grad():
        for s in range(0, n, bs):
            m = torch.from_numpy(marks[s:s + bs]).float()
            t = torch.from_numpy(cum[s:s + bs]).float()
            right, _ = dec.get_states_and_event_left_states(m, t, old_states=p0[s:s + bs])
            h = dec.get_hidden_h(right, t, torch.full((m.shape[0], 1), float(T)))
            Zs.append(h[:, 0, H:H + R].double()); Ds.append(h[:, 0, H + R:].double())
    return torch.cat(Zs), torch.cat(Ds)


hdr("T12  closed loop, marks from the model's own p: mean of q - D at a fixed time")
model = build(mode="full", seed=41)
n, T = 2048, 20.0
(marks, dt, cum), st, secs = run(model, n, T, seed=11)
Z, D = fixed_time_split(model, marks, cum, T, n)
x = (Z ** 2).sum(1) - D.sum(1)
qm = float((Z ** 2).sum(1).mean())
print(f"  centered (the code as is): paths {n}, T = {T:.0f} s, mean rate {st['rate']:.2f}/s, accepted share {st['accept_rate']:.4f}")
print(f"    mean q {qm:.5f}   mean D {float(D.sum(1).mean()):.5f}   mean(q - D) {float(x.mean()):+.5f}   s.e. {float(x.std() / math.sqrt(n)):.5f}   "
      f"z = {float(x.mean() / (x.std() / math.sqrt(n))):+.2f}")
for r in range(model.decoder.R):
    xr = Z[:, r] ** 2 - D[:, r]
    print(f"    channel {r} (memory {1 / float(model.decoder.omega[r]):.0f} s): mean Z^2 {float((Z[:, r] ** 2).mean()):.5f}  mean D {float(D[:, r].mean()):.5f}  "
          f"mean(Z^2 - D) {float(xr.mean()):+.5f}  s.e. {float(xr.std() / math.sqrt(n)):.5f}  mean Z {float(Z[:, r].mean()):+.5f} (s.e. {float(Z[:, r].std() / math.sqrt(n)):.5f})")
print(f"    sampler's own time-averaged cross/self per channel: {[round(v, 4) for v in st.get('sim_cross_over_self', [])]}  [{secs:.0f}s]", flush=True)
del marks, dt, cum

# contrast: same model, centering switched off IN THIS SCRIPT ONLY (the repo has no such switch)
model = build(mode="full", seed=41)
dec = model.decoder


def uncentered(marks_, u_left):
    A = dec.amplitudes(); mf = marks_.float()
    typed = (mf.sum(dim=-1, keepdim=True) > 0).to(A.dtype)
    return A[mf.argmax(dim=-1)] * typed


dec._jumps = uncentered
n, T = 128, 10.0
(marks, dt, cum), st, secs = run(model, n, T, seed=11)
Z, D = fixed_time_split(model, marks, cum, T, n)
x = (Z ** 2).sum(1) - D.sum(1)
print(f"  contrast, uncentered jumps (script-side patch), same marks model: paths {n}, T = {T:.0f} s, mean rate {st['rate']:.2f}/s "
      f"(ceiling {st['ceiling']:.1f}), mean q {float((Z ** 2).sum(1).mean()):.4f}, mean(q - D) {float(x.mean()):+.4f} "
      f"(s.e. {float(x.std() / math.sqrt(n)):.4f})  [{secs:.0f}s]")
print("\ndone")
