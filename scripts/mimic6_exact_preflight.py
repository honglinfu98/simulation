"""GPU pre-flight for mimic6_exact: the same window on the CPU and on the GPU (with TF32
switched on as train.py --allow-tf32 does), then the time of the three things a task spends
its hours on, at the ensemble sizes of the run: a training batch (64 lanes x 1024 arrivals),
a carried validation walk (one lane), and a step of the rollout sampler.

    PYTHONPATH=<snapshot> python3 scripts/mimic6_exact_preflight.py [emitters ...]

M6X_DECODER=mimic6_v4 runs it for mimic6_v4 (the kick as a drive pulse); the evaluator is
then also timed with the decoder's number of paths side by side.
"""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import test_mimic6_exact as tx                                              # noqa: E402
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp   # noqa: E402
from volume_set_mtpp.evaluation import stylized_facts as sf                 # noqa: E402

t6 = tx.t6
K = tx.K
DECODER = os.environ.get("M6X_DECODER", "mimic6_exact")
dev = torch.device("cuda")
print("DECODER", DECODER, flush=True)
print("GPU", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def build(s, device, seed=0, rate=60.0):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=64, time_embedding_size=64, recurrent_hidden_size=64, decoder_type=DECODER,
               s2p2_layers=2, s2p2_scan=True, s2p2_readout="output", target_rate=rate, mark_head="categorical",
               quad_compensator=True, s2p2_consistent_query=True, count_untyped_arrivals=True,
               mimic6_type_rates=t6.type_rates(rate), mimic6_emitters=s, mimic6_ens_single=True, mimic6_ckpt=32)
    return create_volume_set_mtpp(K, cfg, device, use_volume=False).to(device)


def sync():
    torch.cuda.synchronize()


# ---- 1. CPU against GPU, same path of clicked emitters
cpu = torch.device("cpu")
mc = build(48, cpu, seed=3)
with torch.no_grad():
    mc.decoder.amp_raw.mul_(3.0); mc.decoder.bg_table.mul_(3.0)
mg = build(48, dev, seed=3)
mg.load_state_dict(mc.state_dict())
marks, dt = t6.random_stream(4, 97, seed=5)
marks, dt = marks.float(), dt.float()
torch.manual_seed(1)
ref = mc.decoder.window_terms(marks[:, :-1], dt[:, :-1], target_gap=dt[:, -1], target_marks=marks[:, -1])
(ref.nll.mean() + ref.surrogate / 4).backward()
ok = True
for tf32 in (False, True):
    # False: both sides in plain float32, the test of the code.  True: as train.py --allow-tf32,
    # where the backbone's products keep 10 bits (so the kick sizes differ in the fourth digit)
    # and the products of the ensemble must still be full float32.
    torch.backends.cuda.matmul.allow_tf32 = tf32
    mg.zero_grad()
    out = mg.decoder.window_terms(marks[:, :-1].to(dev), dt[:, :-1].to(dev), target_gap=dt[:, -1].to(dev),
                                  target_marks=marks[:, -1].to(dev), labels=ref.labels.to(dev))
    (out.nll.mean() + out.surrogate / 4).backward()
    d_nll = float((out.nll.cpu() - ref.nll).abs().max() / ref.nll.abs().max())
    d_rate = float(((out.rates.cpu() - ref.rates).abs().sum(-1) / ref.rates.sum(-1)).max())    # against the total rate
    worst = 0.0
    for (n, pc), (_, pg) in zip(mc.named_parameters(), mg.named_parameters()):
        if pc.grad is None or float(pc.grad.abs().max()) == 0.0:
            continue
        worst = max(worst, float((pg.grad.cpu() - pc.grad).abs().max() / pc.grad.abs().max()))
    good = (d_nll < 1e-5 and d_rate < 1e-4 and worst < 1e-3) if not tf32 else (d_nll < 1e-3 and d_rate < 1e-2)
    ok = ok and good and torch.backends.cuda.matmul.allow_tf32 == tf32
    print(f"CPU_GPU tf32={tf32}: nll rel diff {d_nll:.2e}  rates diff / total rate {d_rate:.2e}  "
          f"worst gradient rel diff {worst:.2e}  flag after the call {torch.backends.cuda.matmul.allow_tf32}  ok={good}",
          flush=True)
torch.backends.cuda.matmul.allow_tf32 = True

# ---- 2. timings
sizes = [int(x) for x in sys.argv[1:]] or [554, 1111, 1269]
_w = build(64, dev)                                  # first-call costs of CUDA are paid here, not in the timings
_m, _d = t6.random_stream(2, 65, seed=9)
_b = {"input_marks": _m[:, :-1].float().to(dev), "input_times": _d[:, :-1].float().to(dev),
      "target_marks": _m[:, -1].float().to(dev), "target_time": _d[:, -1].float().to(dev)}
_l, _ = _w.compute_loss(_b, dev); _l.backward()
sf.simulate_stream_mimic6_exact(_w, None, dev, 4, 1, 1.0, init_packed=_w.decoder.cold_carry(4, dev))
del _w, _b, _l
res = {"gpu": torch.cuda.get_device_name(0), "cpu_gpu_ok": ok, "sizes": {}}
for s in sizes:
    model = build(s, dev)
    dec = model.decoder
    dec.state_bytes = float(os.environ.get("M6X_STATE_GB", "6")) * 1e9
    r = {}
    # a carried walk, one lane
    marks, dt = t6.random_stream(1, 1025, seed=1)
    b = {"input_marks": marks[:, :-1].float().to(dev), "input_times": dt[:, :-1].float().to(dev),
         "target_marks": marks[:, -1].float().to(dev), "target_time": dt[:, -1].float().to(dev)}
    model.eval()
    with torch.no_grad():
        model.compute_loss(b, dev); sync()
        dec.reset_stats(); dec.collect_stats = True
        t0 = time.time(); model.compute_loss(b, dev); sync(); r["walk_ms_per_arrival"] = 1e3 * (time.time() - t0) / 1024
        dec.collect_stats = False
        t0 = time.time(); model.compute_loss(b, dev); sync(); r["walk_nostats_ms_per_arrival"] = 1e3 * (time.time() - t0) / 1024
        grid = torch.logspace(-7, 1.778, 96, device=dev, dtype=torch.float64)
        t0 = time.time(); dec.window_terms(b["input_marks"], b["input_times"], grid=grid); sync()
        r["evaluator_ms_per_arrival"] = 1e3 * (time.time() - t0) / 1024
        P = int(getattr(dec, "eval_paths", 1))
        if P > 1:                                      # the evaluator's lanes: P paths of one zone
            t0 = time.time()
            dec.window_terms(b["input_marks"].expand(P, -1, -1), b["input_times"].expand(P, -1), grid=grid); sync()
            r["evaluator_paths"] = P
            r["evaluator_paths_ms_per_arrival"] = 1e3 * (time.time() - t0) / 1024
    # a training batch
    marks, dt = t6.random_stream(64, 1025, seed=2)
    b = {"input_marks": marks[:, :-1].float().to(dev), "input_times": dt[:, :-1].float().to(dev),
         "target_marks": marks[:, -1].float().to(dev), "target_time": dt[:, -1].float().to(dev)}
    model.train()
    torch.cuda.reset_peak_memory_stats()
    loss, _ = model.compute_loss(b, dev); loss.backward(); sync(); model.zero_grad()
    t0 = time.time(); loss, _ = model.compute_loss(b, dev); loss.backward(); sync()
    r["train_batch_s"] = time.time() - t0
    r["train_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    r["lane_group"] = dec._lane_group(s, 1024, torch.float32)
    model.zero_grad()
    # the sampler: 96 sequences (3 rollout seeds x 32), a few seconds of arrivals
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    sf.simulate_stream_mimic6_exact(model, None, dev, 96, 1, 4.0, init_packed=dec.cold_carry(96, dev))
    sync()
    st = dict(sf.LAST_THINNING_STATS)
    r["sampler_ms_per_step"] = 1e3 * (time.time() - t0) / max(st["iterations"], 1)
    r["sampler_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
    r["sampler_rounds_per_step"] = st["thinning_rounds_per_step"]
    res["sizes"][s] = r
    print(f"TIMING emitters {s}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    del model, dec, b
    torch.cuda.empty_cache()
print("PREFLIGHT " + json.dumps(res), flush=True)
print("PREFLIGHT_DONE ok=%s" % ok, flush=True)
