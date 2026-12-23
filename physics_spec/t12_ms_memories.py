"""T12 of the cross-check brief (mean-neutral interference in closed loop) at
other channel memories and caps.  Same method as brief_sampler_checks.py: the
repo's exact thinning sampler, marks drawn from the model's own p, then a
replay through the decoder to read Z and D.  Read-only with respect to the repo.

    PYTHONPATH=. python3 physics_spec/t12_ms_memories.py [memories_s] [z_max] [paths] [seconds]
    default: 0.0002,0.002,0.02   6.0   8192   5

Short memories make q a train of brief spikes, so a single read per path is
noisy.  Z and D are read at many fixed times per path (spaced by more than
five of the longest memories), averaged within the path, and the standard
error is taken over paths.
"""
import contextlib
import io
import math
import os
import sys
import time

import torch

from volume_set_mtpp.evaluation import stylized_facts as sf
from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names

MEM = [float(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "0.0002,0.002,0.02").split(",")]
CAP = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
N = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
T = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
K = int(os.environ.get("BRIEF_EVENT_TYPES", "68"))
DEV = torch.device("cpu")
NAMES = _fixed_bfnx_event_names(K)
SIGNS = price_direction_signs(NAMES).tolist()
MO_A = NAMES.index("MO_a_L1")


def build(mode="full", seed=41):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=16,
               decoder_type="ss2p2i", s2p2_layers=2, s2p2_scan=True, s2p2_readout="output",
               ss2p2_wnorm_cap=CAP, target_rate=40.0, mark_head="categorical",
               intf_mode=mode, intf_memories=MEM, intf_q0=0.06, intf_signed_fraction=0.2,
               intf_type_signs=SIGNS, quad_compensator=True, quad_nodes=8, quad_nodes_eval=32,
               count_untyped_arrivals=True)
    m = create_volume_set_mtpp(K, cfg, DEV, use_volume=False)
    m.eval()
    with torch.no_grad():
        m.decoder.amp_raw.mul_(2.0)                     # a channel that is visible in the rate
        m.decoder.mark[-1].bias[MO_A] += 2.0            # net buy pressure in p: abar != 0
    return m


def cold(dec, n):
    init = torch.cat([dec.init_state.detach().reshape(1, -1).expand(n, -1), torch.zeros(n, dec.carry_extra_dim)], dim=1)
    with torch.no_grad():
        return dec.get_states_and_event_left_states(torch.zeros(n, 1, K), torch.zeros(n, 1), old_states=init)[0][:, -1]


def run(model, n, dur, seed):
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        out = sf.simulate_stream_thinning_exact(model, None, DEV, 0, n, seed=seed, duration=dur,
                                                init_packed=cold(model.decoder, n), burn_in=0.0)
    return out, dict(sf.LAST_THINNING_STATS), time.time() - t0


def read(model, marks, cum, times, n, bs=512):
    """Z and D at the given fixed times, [n, len(times), R] each, in double precision."""
    p0 = cold(model.decoder, n).double()
    dec = model.double().decoder
    H, R = dec.recurrent_hidden_size, dec.R
    Zs, Ds = [], []
    with torch.no_grad():
        for s in range(0, n, bs):
            m = torch.from_numpy(marks[s:s + bs]).double()
            t = torch.from_numpy(cum[s:s + bs]).double()
            right, _ = dec.get_states_and_event_left_states(m, t, old_states=p0[s:s + bs])
            h = dec.get_hidden_h(right, t, times.view(1, -1).expand(m.shape[0], -1).contiguous())
            Zs.append(h[..., H:H + R]); Ds.append(h[..., H + R:])
    model.float()
    return torch.cat(Zs), torch.cat(Ds)


model = build()
dec = model.decoder
print(f"memories {MEM} s   z_max {CAP}   types {K}   paths {N}   duration {T} s   "
      f"amplitude of a signed type per channel {[round(float(a) * 2, 3) for a in dec.alpha]}")
(marks, dt, cum), st, secs = run(model, N, T, seed=11)
step = max(0.1, 6.0 * max(MEM))
times = torch.arange(max(0.5, 10.0 * max(MEM)), T + 1e-9, step, dtype=torch.float64)
Z, D = read(model, marks, cum, times, N)
se = lambda x: float(x.std() / math.sqrt(x.numel()))
x = ((Z ** 2).sum(-1) - D.sum(-1)).mean(1)                      # per-path mean over the read times
qm, dm = float((Z ** 2).sum(-1).mean()), float(D.sum(-1).mean())
print(f"closed loop, centered (the code as is): mean rate {st['rate']:.2f}/s, ceiling {st['ceiling']:.1f}/s, "
      f"accepted share {st['accept_rate']:.4f}, max rate/ceiling {st['max_rate_over_ceiling']:.4f}, "
      f"{len(times)} read times per path  [{secs:.0f}s]")
print(f"  mean q {qm:.5f}   mean D {dm:.5f}   mean(q - D) {float(x.mean()):+.5f}   s.e. {se(x):.5f}   "
      f"z = {float(x.mean()) / se(x):+.2f}   s.e. / mean q = {se(x) / qm:.2%}")
for r in range(dec.R):
    xr = (Z[..., r] ** 2 - D[..., r]).mean(1)
    zr = Z[..., r].mean(1)
    print(f"  memory {MEM[r] * 1e3:g} ms: mean Z^2 {float((Z[..., r] ** 2).mean()):.5f}  mean D {float(D[..., r].mean()):.5f}  "
          f"mean(Z^2 - D) {float(xr.mean()):+.5f}  s.e. {se(xr):.5f}  z = {float(xr.mean()) / se(xr):+.2f}   "
          f"mean Z {float(zr.mean()):+.5f} (s.e. {se(zr):.5f})")
print(f"  sampler's own time-averaged cross/self per channel: {[round(v, 4) for v in st.get('sim_cross_over_self', [])]}")
print("done")
