"""Per-event SS2P2 scoring for the wash-trading detector (GPU stage).

For every arrival of the selected event files this writes, per source file,
one ``.npz`` with the quantities the offline detector
(``wash_detect.py``) needs and nothing it does not:

    t          [N] float64  seconds since the file's first arrival
    t0_ns      scalar int64 absolute ns timestamp of the first arrival
    genuine    [N] bool     row carries at least one in-schema mark
    etype      [N] int16    scored (argmax) type index, -1 for untyped rows
    marks      [N, 8] uint8 packed multi-hot of the 62 types
    vol        [N] float32  volume of the scored type (raw units)
    lam_left   [N] float32  ground rate at the left limit t_i^-
    p_type     [N] float32  mark probability of the scored type at t_i^-
    p_sub_left [N, S] f32   subset mark mass at t_i^- (columns SUBSETS)
    Lam_tot    [N] float32  int_{t_{i-1}}^{t_i} lambda  (gap quadrature)
    Lam_sub    [N, S] f32   int_{t_{i-1}}^{t_i} lambda p_A for each subset
    subsets    list[str]    column names of the S axis
    event_names list[str]   62 type names (index order)

Subset masses are what the marked time-change theorem rescales: the
cumulative sum of ``Lam_sub[:, A]`` between consecutive A-arrivals is
Exp(1) under the model, and from any trigger row to the next A-arrival it
is Exp(1) as well (the trigger is a stopping time on the A clock).

State is carried across 1024-event chunks exactly as in
``genuine_eval.streaming_metrics``; every file is a lane and starts cold.
The per-gap integrals use a linear ``--n-grid`` point trapezoid on the
realized gap (as ``_compensator_at``), evaluated through
``decoder.get_hidden_h`` with the history sliced to the gap start, so no
query can see a later state.

``--consistent-query-path`` sets ``decoder.consistent_query_path = True``
so inter-event queries use the training semantics for layers l > 0 (see
s2p2_decoder.get_hidden_h). Off by default; the wash arm turns it on.
"""
from __future__ import annotations

import argparse
import re
import gzip
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from volume_set_mtpp.training.data_loader import (
    load_bfnx_tensors, _selected_jsonl_files, use_checkpoint_event_schema)
from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp
from volume_set_mtpp.evaluation.genuine_eval import _stream_old_states


# Fixed subset catalogue. Order matters: the detector addresses columns by name.
SUBSETS: List[Tuple[str, callable]] = [
    ("MO_b",  lambda n: n.startswith("MO_b")),
    ("MO_a",  lambda n: n.startswith("MO_a")),
    ("IS_b",  lambda n: n.startswith("IS_b")),
    ("IS_a",  lambda n: n.startswith("IS_a")),
    ("LO_b",  lambda n: n.startswith("LO_b")),
    ("LO_a",  lambda n: n.startswith("LO_a")),
    ("CO_b",  lambda n: n.startswith("CO_b")),
    ("CO_a",  lambda n: n.startswith("CO_a")),
    ("LO1_b", lambda n: n == "LO_b_L1"),
    ("LO1_a", lambda n: n == "LO_a_L1"),
    ("CO1_b", lambda n: n == "CO_b_L1"),
    ("CO1_a", lambda n: n == "CO_a_L1"),
    ("IS1_b", lambda n: n == "IS_b_L1"),
    ("IS1_a", lambda n: n == "IS_a_L1"),
]


def subset_matrix(idx_to_event: Dict[int, str], k: int) -> Tuple[np.ndarray, List[str]]:
    names = [idx_to_event[i] for i in range(k)]
    mat = np.zeros((k, len(SUBSETS)), dtype=np.float32)
    for s, (_, pred) in enumerate(SUBSETS):
        for i, n in enumerate(names):
            if pred(n):
                mat[i, s] = 1.0
    return mat, [s for s, _ in SUBSETS]


def first_timestamp_ns(path: str) -> int:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                return int(json.loads(line)["timestamp"])
    return 0


def load_model(checkpoint: str, num_events: int, device, consistent: bool):
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = create_volume_set_mtpp(num_events, cfg, device,
                                   use_volume=cfg.get("use_volume", True),
                                   intensity_type=cfg.get("intensity_type", "dynamic"))
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    if consistent:
        setattr(model.decoder, "consistent_query_path", True)
    return model, cfg


@torch.no_grad()
def score_zones(model, td: torch.Tensor, mk: torch.Tensor, vol: torch.Tensor,
                zones: List[Tuple[int, int]], device, chunk: int, n_grid: int,
                s_mat: torch.Tensor) -> List[Dict[str, np.ndarray]]:
    """Score each zone (one file) as a lane with carried state. Returns per-zone dicts."""
    Bz = len(zones)
    lens = [hi - lo for lo, hi in zones]
    n_steps = max((l + chunk - 1) // chunk for l in lens)
    K = mk.shape[1]
    S = s_mat.shape[1]
    out = [dict(lam_left=[], p_type=[], p_sub_left=[], Lam_tot=[], Lam_sub=[], etype=[], genuine=[])
           for _ in zones]
    fracs = torch.linspace(0.0, 1.0, n_grid, device=device).view(1, -1)      # [1,G]
    carried = None
    t_start = time.time()
    for t in range(n_steps):
        im = torch.zeros(Bz, chunk, K, device=device)
        it = torch.zeros(Bz, chunk, device=device)
        valid = torch.zeros(Bz, chunk, dtype=torch.bool, device=device)
        for z, (lo, hi) in enumerate(zones):
            a = lo + t * chunk
            b = min(a + chunk, hi)
            if a >= b:
                continue
            n = b - a
            im[z, :n] = mk[a:b].to(device)
            it[z, :n] = td[a:b].to(device)
            valid[z, :n] = True
        ts = torch.cumsum(it, dim=1)
        old = carried if t > 0 else None
        states, left = model.decoder.get_states_and_event_left_states(im, ts, old_states=old)
        d = model.get_total_intensity_and_items(left)
        lam_ev = d["total_intensity"].squeeze(-1).clamp_min(1e-8)               # [B,N]
        p_left = d["item_probability"]                                           # [B,N,K]
        genuine = (im.sum(dim=-1) > 0)
        etype = torch.where(genuine, im.argmax(dim=-1), torch.full_like(genuine, -1, dtype=torch.long))
        p_type = p_left.gather(2, etype.clamp_min(0).unsqueeze(-1)).squeeze(-1)  # [B,N]
        p_sub_left = p_left @ s_mat                                              # [B,N,S]

        B, N = it.shape
        t_prev = torch.cat([torch.zeros(B, 1, device=device), ts[:, :-1]], dim=1)
        zt = torch.zeros(B, 1, device=device)
        Lam_tot = torch.zeros(B, N, device=device)
        Lam_sub = torch.zeros(B, N, S, device=device)
        for j in range(N):
            dtj = it[:, j:j + 1].clamp_min(1e-8)                                 # [B,1]
            q = t_prev[:, j:j + 1] + dtj * fracs                                 # [B,G]
            h = model.decoder.get_hidden_h(
                state_values=states[:, :j + 1], state_times=ts[:, :j] if j > 0 else zt,
                timestamps=q)
            dd = model.get_total_intensity_and_items(h)
            lam_q = dd["total_intensity"].squeeze(-1).clamp_min(1e-8)            # [B,G]
            psub_q = dd["item_probability"] @ s_mat                              # [B,G,S]
            w = (dtj / (n_grid - 1))                                             # [B,1]
            Lam_tot[:, j] = (0.5 * (lam_q[:, 1:] + lam_q[:, :-1]) * w).sum(dim=1)
            lsub = lam_q.unsqueeze(-1) * psub_q                                  # [B,G,S]
            Lam_sub[:, j] = (0.5 * (lsub[:, 1:] + lsub[:, :-1]) * w.unsqueeze(-1)).sum(dim=1)

        for z in range(Bz):
            v = valid[z]
            if not bool(v.any()):
                continue
            out[z]["lam_left"].append(lam_ev[z][v].float().cpu().numpy())
            out[z]["p_type"].append(p_type[z][v].float().cpu().numpy())
            out[z]["p_sub_left"].append(p_sub_left[z][v].float().cpu().numpy())
            out[z]["Lam_tot"].append(Lam_tot[z][v].float().cpu().numpy())
            out[z]["Lam_sub"].append(Lam_sub[z][v].float().cpu().numpy())
            out[z]["etype"].append(etype[z][v].cpu().numpy().astype(np.int16))
            out[z]["genuine"].append(genuine[z][v].cpu().numpy())

        last_idx = valid.long().cumsum(dim=1).argmax(dim=1)
        packed_last = states.gather(
            1, (last_idx + 1).view(-1, 1, 1).expand(-1, 1, states.shape[-1])).squeeze(1)
        carried = _stream_old_states(model.decoder, packed_last.detach())
        if (t + 1) % 50 == 0 or t == n_steps - 1:
            print(f"  chunk {t + 1}/{n_steps}  {time.time() - t_start:.0f}s", flush=True)

    res = []
    for z, (lo, hi) in enumerate(zones):
        r = {k: np.concatenate(v) if v else np.zeros((0,)) for k, v in out[z].items()}
        n = hi - lo
        assert r["lam_left"].shape[0] == n, (r["lam_left"].shape, n)
        r["t"] = np.cumsum(td[lo:hi].double().numpy())
        mk_z = mk[lo:hi]
        r["marks"] = np.packbits(mk_z.numpy() > 0, axis=1)
        et = torch.from_numpy(r["etype"].astype(np.int64)).clamp_min(0)
        r["vol"] = torch.expm1(vol[lo:hi].gather(1, et.unsqueeze(1)).squeeze(1)).float().numpy()
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--max-files", type=int, default=None, help="load the first N sorted files")
    ap.add_argument("--file-index", default="all",
                    help="comma list / ranges of file indices to score (0-based, sorted order), or 'all'")
    ap.add_argument("--days", default=None,
                    help="restrict scoring to these days of month (e.g. '23-29' or '6,7,8-9'), parsed from the filename date")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--n-grid", type=int, default=33)
    ap.add_argument("--lanes", type=int, default=8, help="files scored concurrently as lanes")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--consistent-query-path", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    files = _selected_jsonl_files(args.data_dir, args.max_files)
    use_checkpoint_event_schema(args.checkpoint)   # load the data in the checkpoint's vocabulary
    td, mk, vol, _lob, _lf, em, flen = load_bfnx_tensors(args.data_dir, args.max_files, args.cache_dir)
    flen = flen.tolist()
    assert len(flen) == len(files), (len(flen), len(files))
    starts = np.concatenate([[0], np.cumsum(flen)[:-1]]).astype(int)

    if args.file_index == "all":
        sel = list(range(len(files)))
    else:
        sel = []
        for tok in args.file_index.split(","):
            if "-" in tok:
                a, b = tok.split("-"); sel.extend(range(int(a), int(b) + 1))
            else:
                sel.append(int(tok))
    if args.days:
        want = set()
        for tok in args.days.split(","):
            tok = tok.strip()
            if "-" in tok:
                a, b = tok.split("-"); want.update(range(int(a), int(b) + 1))
            elif tok:
                want.add(int(tok))
        def _dom(path):
            m = re.search(r"_(\d{4})-(\d{2})-(\d{2})\.jsonl", Path(path).name)
            return int(m.group(3)) if m else -1
        sel = [i for i in sel if _dom(files[i]) in want]
        print(f"days filter {sorted(want)} -> {len(sel)} files", flush=True)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    todo = []
    for i in sel:
        name = Path(files[i]).name.replace(".jsonl.gz", "").replace(".jsonl", "")
        dst = out_dir / f"{name}.npz"
        if dst.exists() and not args.overwrite:
            print(f"SKIP_EXISTS {dst}"); continue
        todo.append((i, dst))
    if not todo:
        print("nothing to do"); return

    model, cfg = load_model(args.checkpoint, em.num_events, device, args.consistent_query_path)
    s_mat_np, s_names = subset_matrix(em.idx_to_event, em.num_events)
    s_mat = torch.from_numpy(s_mat_np).to(device)
    ev_names = [em.idx_to_event[i] for i in range(em.num_events)]
    print(f"SCORE files={len(todo)} events={sum(flen[i] for i, _ in todo)} device={device} "
          f"consistent_query_path={args.consistent_query_path} n_grid={args.n_grid}", flush=True)

    for b0 in range(0, len(todo), args.lanes):
        batch = todo[b0:b0 + args.lanes]
        zones = [(int(starts[i]), int(starts[i] + flen[i])) for i, _ in batch]
        print(f"lanes {[Path(files[i]).name for i, _ in batch]}", flush=True)
        res = score_zones(model, td, mk, vol, zones, device, args.chunk, args.n_grid, s_mat)
        for (i, dst), r in zip(batch, res):
            r["t0_ns"] = np.int64(first_timestamp_ns(files[i]))
            r["subsets"] = np.array(s_names)
            r["event_names"] = np.array(ev_names)
            r["source_file"] = np.array(Path(files[i]).name)
            r["checkpoint"] = np.array(args.checkpoint)
            r["consistent_query_path"] = np.array(bool(args.consistent_query_path))
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **r)
            os.replace(tmp, dst)
            print(f"WROTE {dst} n={r['t'].shape[0]} genuine={int(r['genuine'].sum())} "
                  f"mean_Lam_tot={float(r['Lam_tot'].mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
