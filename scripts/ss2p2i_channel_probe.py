#!/usr/bin/env python3
"""How far are the centered jumps from mean-zero on REAL data?

The interference channel deposits J_i = a_{e_i} - sum_e p(e | t_i) a_e.  Under
the model's own marks the jumps are martingale differences, so the squared
state equals its self terms on average (Proposition 3).  On real data that
holds only as far as the mark head predicts the SIGN of the order flow, and
real order-flow signs are persistent.  This probe measures the gap with any
checkpoint that has an SS2P2 backbone and mark head -- including checkpoints
trained before the channel existed -- by attaching the channel at its
initial amplitudes (a_{e,r} = s_e alpha_r) and walking a split with carried
state.  Nothing is trained.

Per channel memory it prints the time averages E[Z_r^2] and E[D_r] and their
ratio minus one (0 under Proposition 3), and the autocorrelation of the sign
residual r_i = s_{e_i} - E_p[s] against that of the raw sign s_{e_i}.

Usage:
  ss2p2i_channel_probe.py --checkpoint CKPT --data-dir DIR [--cache-dir C]
      [--max-files 7] [--seq-length 1024] [--split val] [--memories 0.5,2,20,200,2000]
      [--untrained-mark-head] [--output out.json]
"""
import argparse
import json

import numpy as np
import torch

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs
from volume_set_mtpp.training.data_loader import (
    create_bfnx_dataloaders, ZoneStreamLoader, scored_type_fraction, resolve_split)

LAGS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def acf_at(x: np.ndarray, lags) -> list:
    x = x - x.mean()
    v = float((x * x).mean())
    return [float((x[:-k] * x[k:]).mean() / v) if len(x) > k and v > 0 else float("nan") for k in lags]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--max-files", type=int, default=7)
    ap.add_argument("--seq-length", type=int, default=1024)
    ap.add_argument("--split", choices=["train", "val", "test"], default="val")
    ap.add_argument("--memories", default="0.5,2,20,200,2000")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--untrained-mark-head", action="store_true",
                    help="re-initialise the mark head (the state the channel sees at step 0 of training)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many windows per zone (0 = all)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    dl = dict(cache_dir=args.cache_dir) if args.cache_dir else {}
    dl.update(resolve_split(cfg, None, None))
    train_loader, val_loader, test_loader, em = create_bfnx_dataloaders(
        args.data_dir, 8, args.seq_length, args.seq_length, args.max_files, num_workers=0,
        stateful_train=False, **dl)
    ds = {"train": train_loader, "val": val_loader, "test": test_loader}[args.split].dataset
    names = [em.idx_to_event[i] for i in range(em.num_events)]
    signs = price_direction_signs(names)
    memories = [float(x) for x in args.memories.split(",")]
    rho = scored_type_fraction(train_loader.dataset, signs != 0)
    rate = float(cfg.get("target_rate", train_loader.dataset.split_rate()))

    trained_as = cfg.get("decoder_type")
    cfg.update(decoder_type="ss2p2i", intf_memories=memories, intf_q0=0.06, intf_mode="full",
               intf_signed_fraction=rho, intf_type_signs=signs.tolist(), target_rate=rate)
    model = create_volume_set_mtpp(em.num_events, cfg, device, use_volume=cfg.get("use_volume", False))
    sd = {k: v for k, v in ck["model_state_dict"].items()
          if not k.startswith(("decoder.amp_raw", "decoder.omega", "decoder.alpha", "decoder.type_signs"))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith(("decoder.amp_raw", "decoder.omega", "decoder.alpha",
                                                   "decoder.type_signs"))]
    if bad or unexpected:
        raise SystemExit(f"checkpoint does not fit the SS2P2 backbone: missing {bad} unexpected {list(unexpected)}")
    dec = model.decoder
    if args.untrained_mark_head:
        torch.manual_seed(0)
        for m in dec.mark:
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
    model.eval()
    print(f"PROBE checkpoint={args.checkpoint} (trained as {trained_as}) split={args.split} "
          f"mark head={'UNTRAINED' if args.untrained_mark_head else 'trained'} memories={memories} "
          f"rho={rho:.4f} rate={rate:.3f} alpha={[round(a, 5) for a in dec.alpha.tolist()]}", flush=True)

    stream = ZoneStreamLoader(ds)
    L, H, E = dec.num_layers, dec.recurrent_hidden_size, dec.carry_extra_dim
    init_row = torch.cat([dec.init_state.detach().reshape(-1), torch.zeros(E, device=device)]).to(device)
    carried = init_row.unsqueeze(0).repeat(len(stream.lanes), 1)
    dec.reset_stats()
    dec.collect_stats = True
    res_chunks = [[] for _ in stream.lanes]
    sgn_chunks = [[] for _ in stream.lanes]
    a0 = float(dec.alpha[0])
    with torch.no_grad():
        for step, batch in enumerate(stream):
            if args.max_steps and step >= args.max_steps:
                break
            lanes = batch["lane_ids"].to(device)
            marks = batch["input_marks"].to(device).float()
            ts = torch.cumsum(batch["input_times"].to(device).float().clamp_min(0.0), dim=1)
            old = carried[lanes].clone()
            if step == 0:
                old[:] = init_row
            right, left = dec.get_states_and_event_left_states(marks, ts, old_states=old)
            packed = right[:, -1]
            carried[lanes] = torch.cat([packed[:, :L * H], packed[:, -E:]], dim=1)
            # sign residual r_i = s_{e_i} - E_p[s]: the first channel's jump in units of alpha
            J = dec._jumps(marks, left[..., :H])[..., 0] / a0                    # [b, N]
            typed = marks.sum(dim=-1) > 0
            s_raw = dec.type_signs[marks.argmax(dim=-1)] * typed
            for row, z in enumerate(lanes.tolist()):
                res_chunks[z].append(J[row].cpu().numpy())
                sgn_chunks[z].append(s_raw[row].cpu().numpy())
    dec.collect_stats = False
    st = dec.stats_summary()
    res = [np.concatenate(c) for c in res_chunks if c]
    sgn = [np.concatenate(c) for c in sgn_chunks if c]
    n = sum(len(x) for x in res)
    acf_res = np.nanmean([acf_at(x, LAGS) for x in res], axis=0).tolist()
    acf_sgn = np.nanmean([acf_at(x, LAGS) for x in sgn], axis=0).tolist()
    out = {"checkpoint": args.checkpoint, "split": args.split, "arrivals": n,
           "mark_head": "untrained" if args.untrained_mark_head else "trained",
           "memories_s": memories, "rho": rho, "alpha": dec.alpha.tolist(),
           "E_Z2": st["z2"], "E_D": st["d"], "cross_over_self": st["cross_over_self"],
           "mean_sign_residual": float(np.mean([x.mean() for x in res])),
           "mean_raw_sign": float(np.mean([x.mean() for x in sgn])),
           "lags_events": LAGS, "acf_sign_residual": acf_res, "acf_raw_sign": acf_sgn}
    print("memory (s)        " + "  ".join(f"{m:>9g}" for m in memories))
    print("E[Z^2] (real)     " + "  ".join(f"{v:9.4g}" for v in st["z2"]))
    print("E[D]   (real)     " + "  ".join(f"{v:9.4g}" for v in st["d"]))
    print("cross / self      " + "  ".join(f"{v:9.3g}" for v in st["cross_over_self"]))
    print(f"mean sign residual {out['mean_sign_residual']:+.5f}   mean raw sign {out['mean_raw_sign']:+.5f}")
    print("lag (arrivals)    " + "  ".join(f"{k:>7d}" for k in LAGS))
    print("acf raw sign      " + "  ".join(f"{v:7.4f}" for v in acf_sgn))
    print("acf sign residual " + "  ".join(f"{v:7.4f}" for v in acf_res))
    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
