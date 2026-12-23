"""Numerical checks for physics_spec/mimic3_mimic4_table.md.

Each block tests one row of the comparison table against the decoders as they
are in the working tree (volume_set_mtpp/models/mimic2_decoder.py with the
mimic3 switches, volume_set_mtpp/models/mimic4_decoder.py).  The two models are
built from the configurations of the cluster tasks btc/mimic3-s1 and
btc/mimic4-s1 (the two json files next to this script), so "start" means the
starting values of those runs.  "generic" is the same model with the learned
quantities moved away from their starting values, so that no check passes
because of a special starting value.

    python3 physics_spec/mimic3_mimic4_table_checks.py

Runs on the CPU in double precision, about half a minute.
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from volume_set_mtpp.training.train import create_model  # noqa: E402

K = 68
CPU = torch.device("cpu")
OUT = {}


def say(*a):
    print(*a, flush=True)


def build(cfg_name, seed=1):
    cfg = json.load(open(os.path.join(HERE, cfg_name)))
    torch.manual_seed(seed)
    m = create_model(K, dict(cfg), CPU).double().eval()
    return m


def generic3(model):
    m = copy.deepcopy(model)
    d = m.decoder
    torch.manual_seed(11)
    with torch.no_grad():
        d.amp_raw.copy_(torch.randn_like(d.amp_raw))
        d.ref_raw.copy_(1.0 + 0.5 * torch.randn_like(d.ref_raw))
        d.log_gain.fill_(math.log(450.0))
    return m


def generic4(model):
    m = copy.deepcopy(model)
    d = m.decoder
    torch.manual_seed(12)
    with torch.no_grad():
        d.mem_raw.normal_(0.0, 0.3)
        d.ref_raw.normal_(0.0, 0.3)
    return m


def zero_tables(model):
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.decoder.amp_raw.zero_()
        m.decoder.bg_table.zero_()
    return m


def scale_tables(model, eps):
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.decoder.amp_raw.mul_(eps)
        m.decoder.bg_table.mul_(eps)
    return m


def num_rank(M, tol=1e-9):
    sv = torch.linalg.svdvals(M)
    return int((sv > tol * sv[0]).sum()), sv


def parts3(d):
    L = d.analysers().double()
    b = d.reference_amplitudes().double()
    om = d.omega.double()
    return L, b, float(d.gain()), om, 2.0 * om, d.amplitudes().double(), d.bg_table.double()


def parts4(d):
    P = d._params(torch.float64)
    return P, d.amplitudes().double(), d.bg_table.double()


def rates3(d, psi):
    """lambda_e (kappa = 1) for fields psi [..., n]."""
    return float(d.gain()) * d.field_type_rates(psi)


def q5(x):
    x = torch.as_tensor(x, dtype=torch.float64).flatten()
    return [float(x.min()), float(torch.quantile(x, 0.5)), float(x.max())]


# ----------------------------------------------------------------------------- row 1: state
@torch.no_grad()
def row1_identities(tag, d3):
    L, b, s, om, gam, A, C = parts3(d3)
    n = d3.n
    r = {}
    r["balance_max_abs_sum_beta_l"] = float((b @ L).abs().max())
    r["LtL_minus_diag_gamma_rel"] = float((L.t() @ L - torch.diag(gam)).abs().max() / gam.max())
    psi = torch.randn(200, n, dtype=torch.float64) * torch.logspace(-3, 1, 200, dtype=torch.float64).unsqueeze(1)
    tot = d3.field_rate(psi)
    r["sum_type_rates_vs_total_rel"] = float(((rates3(d3, psi).sum(-1) - tot) / tot).abs().max())
    OUT[f"row1_{tag}_mimic3"] = r


def row1_jacobians(tag, d3, d4):
    L, b, s, om, gam, A, C = parts3(d3)
    n = d3.n
    r3 = {}
    J0 = torch.autograd.functional.jacobian(lambda p: rates3(d3, p), torch.zeros(n, dtype=torch.float64))
    pred = 2.0 * s * b.unsqueeze(1) * L
    r3["jac_at_zero_vs_2_s_beta_l_rel"] = float((J0 - pred).abs().max() / pred.abs().max())
    r3["jac_rank_at_zero"] = num_rank(J0)[0]
    torch.manual_seed(3)
    Jr = torch.autograd.functional.jacobian(lambda p: rates3(d3, p), 0.3 * torch.randn(n, dtype=torch.float64))
    r3["jac_shape"] = list(Jr.shape)
    r3["jac_rank_at_random_field"] = num_rank(Jr)[0]
    OUT.setdefault(f"row1_{tag}_mimic3", {}).update(r3)
    th = (torch.rand(K, dtype=torch.float64) - 0.5) * 3.0
    J4 = torch.autograd.functional.jacobian(lambda t: d4.field_type_rates(t), th)
    off = J4 - torch.diag(torch.diagonal(J4))
    OUT[f"row1_{tag}_mimic4"] = {"jac_shape": list(J4.shape), "jac_offdiag_max_abs": float(off.abs().max()),
                                 "jac_diag_min_abs": float(torch.diagonal(J4).abs().min()),
                                 "jac_rank": num_rank(J4)[0]}


# ----------------------------------------------------------------------------- row 2: memories
@torch.no_grad()
def row2(tag, d3, d4):
    torch.manual_seed(4)
    n = d3.n
    u = torch.cat([torch.zeros(1, dtype=torch.float64), torch.logspace(-8, 3, 700, dtype=torch.float64)])
    M = 400
    psi = torch.randn(M, n, dtype=torch.float64) * (10.0 ** (torch.rand(M, 1, dtype=torch.float64) * 4.0 - 3.0))
    path = d3._decay_field(psi.unsqueeze(1), u.unsqueeze(0).expand(M, -1))               # [M, U, n]
    lam = d3.field_rate(path)                                                           # [M, U]
    rise = (lam[:, 1:] - lam[:, :-1]) / lam[:, :-1]
    typ = rates3(d3, path)                                                              # [M, U, K]
    t_rise = (typ.max(dim=1).values > typ[:, 0] * (1 + 1e-9)).double().mean()
    OUT[f"row2_{tag}_mimic3"] = {"total_rate_largest_relative_rise_in_a_gap": float(rise.max()),
                                 "share_of_type_rates_that_rise_somewhere": float(t_rise),
                                 "distinct_decay_rates": int(torch.unique(d3.omega).numel())}
    P, A, C = parts4(d4)
    th0 = (torch.rand(M, K, dtype=torch.float64) - 0.5) * 3.0
    th = d4._decay_field(th0.unsqueeze(1), u.unsqueeze(0).expand(M, -1))                 # [M, U, K]
    xi0 = torch.tan(th0).unsqueeze(1)
    e = torch.exp(-u.view(1, -1, 1) * P.om)
    num, den = xi0 * e, 1.0 - P.q * xi0 * (1.0 - e)
    # tan(theta) = num / den, compared without dividing: sin(theta) den - cos(theta) num = 0
    resid = (torch.sin(th) * den - torch.cos(th) * num) / torch.sqrt(num * num + den * den)
    lam4 = d4.field_rate(th)                                                            # [M, U]
    inc = (lam4[:, 1:] - lam4[:, :-1]) / lam4[:, :-1]
    rises = (inc.max(dim=1).values > 1e-9).double().mean()                              # not monotone
    above = (lam4.max(dim=1).values > lam4[:, 0] * (1 + 1e-9)).double().mean()          # exceeds its value at the gap start
    th_neg = torch.atan(torch.full((1, K), -0.5, dtype=torch.float64))                  # every ratio at -0.5
    lam_neg = d4.field_rate(d4._decay_field(th_neg.unsqueeze(1), u.unsqueeze(0)))[0]
    # the logistic equation d xi / du = - omega xi (1 - q xi), by a central difference at u = 0
    h = 1e-6 / P.om
    c0, x0 = torch.cos(th0), torch.sin(th0)
    cp, xp = c0 - P.q * (-torch.expm1(-P.om * h)) * x0, x0 * torch.exp(-P.om * h)
    xi = torch.tan(th0)
    dxi = (xp / cp - xi) / h
    pred = -P.om * xi * (1.0 - P.q * xi)
    ok = (xi.abs() < 5.0)
    OUT[f"row2_{tag}_mimic4"] = {"closed_form_of_the_ratio_max_residual": float(resid.abs().max()),
                                 "share_of_states_whose_total_rate_increases_somewhere": float(rises),
                                 "share_of_states_whose_total_rate_exceeds_its_start": float(above),
                                 "largest_relative_increase_between_grid_points": float(inc.max()),
                                 "all_ratios_at_minus_0.5_rate_start_and_end": [float(lam_neg[0]), float(lam_neg[-1])],
                                 "logistic_equation_rel_error": float(((dxi - pred).abs() / (pred.abs() + 1e-12))[ok].max()),
                                 "distinct_decay_rates": int(torch.unique(P.om).numel()),
                                 "memories_s_min_median_max": q5(d4.memories())}


# ----------------------------------------------------------------------------- row 3: gain and bounds
@torch.no_grad()
def row3(tag, d3, d4):
    L, b, s, om, gam, A, C = parts3(d3)
    n = d3.n
    l2 = (L * L).sum(-1)
    root = torch.sqrt(0.25 * l2 * l2 + b * b * l2)
    hi3 = s * (b * b + 0.5 * l2 + root)
    lo3 = s * b ** 4 / (b * b + 0.5 * l2 + root)             # = s (beta^2 + l^2/2 - root), without cancellation
    worst = mid = 0.0
    for e in range(0, K, 7):                                 # eigenvalues of (L_e + beta_e)^T (L_e + beta_e) on R^19
        D = b[e] * torch.eye(n + 1, dtype=torch.float64)
        D[0, 1:] += L[e]
        ev = torch.linalg.svdvals(D) ** 2                    # descending: [top, beta^2 (17 times), bottom]
        worst = max(worst, abs(float(s * ev[0] / hi3[e]) - 1.0), abs(float(s * ev[-1] / lo3[e]) - 1.0))
        mid = max(mid, float((ev[1:-1] / (b[e] * b[e]) - 1.0).abs().max()))
    torch.manual_seed(5)
    psi = torch.randn(20000, n, dtype=torch.float64) * (10.0 ** (torch.rand(20000, 1, dtype=torch.float64) * 8.0 - 6.0))
    r = rates3(d3, psi)
    floor, ceil = d3.rate_bounds()
    small = psi[:200] * 0 + 0.3 * torch.randn(200, n, dtype=torch.float64)
    long = torch.full((200,), 1e5, dtype=torch.float64)
    field_part = d3.closed_gap_compensators(small, long) - floor * long
    stored3 = s * torch.log1p((small * small).sum(-1))
    stored_rel3 = float(((field_part - stored3) / stored3).abs().max())
    OUT[f"row3_{tag}_mimic3"] = {
        "gain": s, "reference_rate_s_beta2": float(s * (b * b).sum()),
        "total_rate_floor": floor, "total_rate_ceiling": ceil,
        "type_band_formula_vs_eigenvalues_rel": worst,
        "other_17_eigenvalues_vs_beta2_rel": mid,
        "stored_arrivals_vs_field_part_of_a_long_gap_rel": stored_rel3,
        "sampled_type_rates_inside_band": bool(((r <= hi3 * (1 + 1e-9)) & (r >= lo3 * (1 - 1e-9) - 1e-9)).all()),
        "type_rate_upper_end_per_s_min_median_max": q5(hi3),
        "type_rate_upper_end_over_reference_min_median_max": q5(hi3 / (s * b * b)),
        "sum_of_type_upper_ends": float(hi3.sum()),
    }
    P, A4, C4 = parts4(d4)
    lo, hi = d4.rate_band()
    b4, q = P.b, P.q
    f_hi = b4 * b4 * (torch.sqrt(1 + 1 / (q * q)) + 1 / q) ** 2
    f_lo = b4 * b4 * (torch.sqrt(1 + 1 / (q * q)) - 1 / q) ** 2
    th = torch.linspace(-math.pi / 2, math.pi / 2, 200001, dtype=torch.float64).unsqueeze(1)
    worst_hi = worst_lo = 0.0
    for e0 in range(0, K, 17):
        sl = slice(e0, min(e0 + 17, K))
        c, x = torch.cos(th), torch.sin(th)
        amp = P.sg[sl] * x + P.b[sl] * c
        rr = amp * amp + (P.b[sl] * x) ** 2
        worst_hi = max(worst_hi, float((rr.max(0).values / hi[sl] - 1).abs().max()))
        worst_lo = max(worst_lo, float((rr.min(0).values / lo[sl] - 1).abs().max()))
    torch.manual_seed(13)
    th_s = (torch.rand(200, K, dtype=torch.float64) - 0.5) * 1.0
    long = torch.full((200,), 1e5, dtype=torch.float64)
    field4 = d4.closed_gap_compensators(th_s, long) - float((b4 * b4).sum()) * long
    stored4 = d4.stored_arrivals(th_s)
    OUT[f"row3_{tag}_mimic4"] = {
        "stored_arrivals_vs_field_part_of_a_long_gap_abs": float((field4 - stored4).abs().max()),
        "stored_arrivals_of_these_states_min_median_max": q5(stored4),
        "reference_rate_sum_beta2": float((b4 * b4).sum()),
        "band_low_sum": float(lo.sum()), "band_high_sum": float(hi.sum()),
        "band_closed_form_rel": float(max(((f_hi - hi) / hi).abs().max(), ((f_lo - lo) / lo).abs().max())),
        "band_product_vs_beta4_rel": float(((lo * hi) / b4 ** 4 - 1).abs().max()),
        # arrivals above the reference in one memory time at the top of the band: 1 + sqrt(1 + q^2)
        "excess_per_memory_vs_1_plus_sqrt_1_plus_q2_rel": float((((hi - b4 * b4) / P.om) / (1 + torch.sqrt(1 + q * q)) - 1).abs().max()),
        "excess_per_memory_at_top_min_median_max": q5((hi - b4 * b4) / P.om),
        "band_vs_grid_search_rel": max(worst_hi, worst_lo),
        "q_min_median_max": q5(q),
        "upper_end_over_reference_min_median_max": q5(hi / (b4 * b4)),
        "lower_end_over_reference_min_median_max": q5(lo / (b4 * b4)),
        "upper_end_per_s_min_median_max": q5(hi),
    }


@torch.no_grad()
def row3_copies(d3):
    """Two copies of the mimic3 system with a pooled record (the reading of the gain as s emitters)."""
    L, b, s, om, gam, A, C = parts3(d3)
    n = d3.n
    torch.manual_seed(6)
    psi = 0.3 * torch.randn(n, dtype=torch.float64) / math.sqrt(n)
    Psi = torch.cat([torch.ones(1, dtype=torch.float64), psi])
    I = torch.eye(n + 1, dtype=torch.float64)

    def det(e):
        D = b[e] * I.clone()
        D[0, 1:] += L[e]
        return D

    one = lambda P_: torch.stack([((det(e) @ P_) ** 2).sum() / (P_ ** 2).sum() for e in range(K)])
    R = one(Psi)
    two = torch.kron(Psi, Psi)
    e_click = 9
    D = det(e_click)
    Psi_c = D @ Psi
    pooled_before = torch.stack([(((torch.kron(det(e), I) @ two) ** 2).sum()
                                  + ((torch.kron(I, det(e)) @ two) ** 2).sum()) / (two ** 2).sum() for e in range(0, K, 9)])
    a, c = torch.kron(D, I) @ two, torch.kron(I, D) @ two            # the two branches of a pooled click
    w = (a ** 2).sum() + (c ** 2).sum()
    pooled_after = torch.stack([(((torch.kron(det(e), I) @ a) ** 2).sum() + ((torch.kron(I, det(e)) @ a) ** 2).sum()
                                 + ((torch.kron(det(e), I) @ c) ** 2).sum() + ((torch.kron(I, det(e)) @ c) ** 2).sum()) / w
                                for e in range(0, K, 9)])
    Rc = one(Psi_c)
    idx = torch.arange(0, K, 9)
    OUT["row3_two_copies"] = {
        "pooled_rate_before_vs_2R_rel": float((pooled_before / (2 * R[idx]) - 1).abs().max()),
        "pooled_rate_after_vs_R(psi_c)+R(psi)_rel": float((pooled_after / (Rc[idx] + R[idx]) - 1).abs().max()),
        "change_of_rate_mimic3_over_exact_min_max": [float(((2 * Rc[idx] - 2 * R[idx]) / (pooled_after - 2 * R[idx])).min()),
                                                      float(((2 * Rc[idx] - 2 * R[idx]) / (pooled_after - 2 * R[idx])).max())],
    }


# ----------------------------------------------------------------------------- rows 4 and 5: the arrival
def one_arrival_per_lane():
    """K lanes; lane e receives one arrival of type e after a gap of zero."""
    marks = torch.eye(K, dtype=torch.float64).unsqueeze(1)          # [K, 1, K]
    dt = torch.zeros(K, 1, dtype=torch.float64)
    return marks, dt


@torch.no_grad()
def row4(tag, m3, m4):
    marks, dt = one_arrival_per_lane()
    torch.manual_seed(7)
    # ---- mimic3
    d3 = m3.decoder
    n, Pm = d3.n, d3.P
    L, b, s, om, gam, A, C = parts3(d3)
    psi = 0.05 * torch.randn(n, dtype=torch.float64) / torch.sqrt(gam / gam.min()) ** 0.5
    psi0 = psi.unsqueeze(0).expand(K, -1).contiguous()
    sizes3 = d3.beta.double() * torch.randn(Pm, dtype=torch.float64)                    # stand-in for b(t_i), [P]
    kick3 = sizes3.view(1, 1, Pm).expand(K, 1, Pm).contiguous()
    d3z = zero_tables(m3).decoder
    right, left = d3z._field_scan(marks, dt, kick3, psi0)
    after = right[:, 1]                                                                 # [K, n]: lane e = click of e
    f = d3.click_factors(psi0, torch.arange(K))
    ratio = after / psi0
    before_r, after_r = rates3(d3, psi0), rates3(d3, after)
    changed = ((after_r / before_r - 1).abs() > 1e-9).sum(dim=1)                        # types whose rate changed, per lane
    cosine = F.cosine_similarity(after, psi0, dim=1).abs()
    r_own = (psi0 * L).sum(-1) / b                                                       # r for each type
    right_f, _ = d3._field_scan(marks, dt, kick3, psi0)
    p = before_r / before_r.sum(-1, keepdim=True)
    jump = torch.cat([A - p @ A, (C - p @ C) * sizes3], dim=1)                           # row e' = G (1_e' - p)
    OUT[f"row4_{tag}_mimic3"] = {
        "click_factor_same_for_all_18_modes_max_spread": float((ratio - f.unsqueeze(1)).abs().max()),
        "click_factor_vs_1_over_1_plus_r": float((f - 1.0 / (1.0 + r_own)).abs().max()),
        "click_factor_min_median_max": q5(f),
        "direction_of_the_field_kept_min_abs_cosine": float(cosine.min()),
        "types_whose_rate_changes_per_click_min_max": [int(changed.min()), int(changed.max())],
        "rate_change_of_other_types_median_abs_rel": float((after_r / before_r - 1).abs().median()),
        "state_after_arrival_vs_f_psi_plus_jump": float((right_f[:, 1] - (f.unsqueeze(1) * psi0 + jump)).abs().max()),
    }
    # ---- mimic4
    d4 = m4.decoder
    P, A4, C4 = parts4(d4)
    th = (torch.rand(K, dtype=torch.float64) - 0.5) * 1.6
    th0 = th.unsqueeze(0).expand(K, -1).contiguous()
    sizes = d4.kick_unit.double() * torch.randn(K, dtype=torch.float64)                 # stand-in for b(t_i), [K]
    sz = sizes.view(1, 1, K).expand(K, 1, K).contiguous()
    d4z = zero_tables(m4).decoder
    right, left = d4z._field_scan(marks, dt, sz, th0)
    xi0, xi1 = torch.tan(th0), torch.tan(right[:, 1])
    eye = torch.eye(K, dtype=torch.bool)
    click_pred = torch.diagonal(xi0) / (1.0 + 2.0 * torch.diagonal(xi0) / P.q)
    r0, r1 = d4.field_type_rates(th0), d4.field_type_rates(right[:, 1])
    right_f, _ = d4._field_scan(marks, dt, sz, th0)
    p = r0 / r0.sum(-1, keepdim=True)
    k = (A4 - p @ A4) + (C4 - p @ C4) * sizes                                            # row e' = kicks of an arrival of e'
    xi_f = torch.tan(right_f[:, 1])
    pred = xi0 + k
    pred[eye] = click_pred + torch.diagonal(k)
    OUT[f"row4_{tag}_mimic4"] = {
        "other_emitters_unchanged_by_the_click_max_abs": float((xi1 - xi0)[~eye].abs().max()),
        "own_emitter_vs_xi_over_1_plus_2xi_over_q": float((torch.diagonal(xi1) - click_pred).abs().max()),
        "rates_of_other_types_unchanged_max_abs_rel": float(((r1 / r0 - 1).abs())[~eye].max()),
        "types_whose_rate_changes_per_click_max": int(((r1 / r0 - 1).abs() > 1e-9).sum(dim=1).max()),
        "state_after_arrival_vs_click_plus_kick": float((xi_f - pred).abs().max()),
    }


@torch.no_grad()
def row5(tag, m3, m4):
    marks, dt = one_arrival_per_lane()
    eps = 1e-9
    torch.manual_seed(8)
    out3, out4 = {}, {}
    # ---- mimic3: response of the rate of type e (row) to an arrival of type e' (column), from the empty field
    d3 = m3.decoder
    n, Pm = d3.n, d3.P
    L, b, s, om, gam, A, C = parts3(d3)
    sizes3 = d3.beta.double() * torch.randn(Pm, dtype=torch.float64)
    kick3 = sizes3.view(1, 1, Pm).expand(K, 1, Pm).contiguous()
    d3e = scale_tables(m3, eps).decoder
    right, _ = d3e._field_scan(marks, dt, kick3, None)
    base = rates3(d3, torch.zeros(1, n, dtype=torch.float64))                            # [1, K]
    p0 = (base / base.sum()).squeeze(0)
    G3 = torch.cat([A.t(), sizes3.unsqueeze(1) * C.t()], dim=0)                          # [18, 68]
    centre = torch.eye(K, dtype=torch.float64) - p0.unsqueeze(1) @ torch.ones(1, K, dtype=torch.float64)
    for lag in (0.0, 1e-3, 1.0):
        after = d3._decay_field(right[:, 1], torch.full((K,), lag, dtype=torch.float64))
        Rm = ((rates3(d3, after) - base) / eps).t()                                      # [e, e']
        Rf = 2.0 * s * (b.unsqueeze(1) * L) @ torch.diag(torch.exp(-om * lag)) @ G3 @ centre
        out3[f"lag_{lag:g}s"] = {
            "formula_vs_decoder_rel": float((Rm - Rf).abs().max() / Rf.abs().max()),
            "rank_of_the_68x68_response": num_rank(Rf)[0],
            "column_sums_over_largest_entry": float(Rf.sum(0).abs().max() / Rf.abs().max()),
        }
    out3["rank_of_G"] = num_rank(G3)[0]
    out3["numbers_in_A_C_Q"] = int(A.numel() + C.numel() + L.numel())
    # tables off, field not empty: what an arrival of e' does to the other types
    psi = 0.05 * torch.randn(n, dtype=torch.float64) / torch.sqrt(gam / gam.min()) ** 0.5
    psi0 = psi.unsqueeze(0).expand(K, -1).contiguous()
    rz, _ = zero_tables(m3).decoder._field_scan(marks, dt, kick3, psi0)
    b0, a0 = rates3(d3, psi0), rates3(d3, rz[:, 1])
    eye = torch.eye(K, dtype=torch.bool)
    out3["tables_off_change_of_other_types_median_abs_rel"] = float(((a0 / b0 - 1).abs())[~eye].median())
    OUT[f"row5_{tag}_mimic3"] = out3
    # ---- mimic4
    d4 = m4.decoder
    P, A4, C4 = parts4(d4)
    sizes = d4.kick_unit.double() * torch.randn(K, dtype=torch.float64)
    sz = sizes.view(1, 1, K).expand(K, 1, K).contiguous()
    d4e = scale_tables(m4, eps).decoder
    right, _ = d4e._field_scan(marks, dt, sz, None)
    base = d4.field_type_rates(torch.zeros(1, K, dtype=torch.float64))
    p0 = (base / base.sum()).squeeze(0)
    G4 = A4.t() + sizes.unsqueeze(1) * C4.t()                                            # [68, 68]: row = emitter, column = arriving type
    centre = torch.eye(K, dtype=torch.float64) - p0.unsqueeze(1) @ torch.ones(1, K, dtype=torch.float64)
    for lag in (0.0, 1e-3, 1.0):
        after = d4._decay_field(right[:, 1], torch.full((K,), lag, dtype=torch.float64))
        Rm = ((d4.field_type_rates(after) - base) / eps).t()
        Rf = 2.0 * torch.diag(P.b * P.sg * torch.exp(-P.om * lag)) @ G4 @ centre
        out4[f"lag_{lag:g}s"] = {
            "formula_vs_decoder_rel": float((Rm - Rf).abs().max() / Rf.abs().max()),
            "rank_of_the_68x68_response": num_rank(Rf)[0],
            "column_sums_over_largest_entry": float(Rf.sum(0).abs().max() / Rf.abs().max()),
        }
    out4["rank_of_G"] = num_rank(G4)[0]
    out4["numbers_in_A_C"] = int(A4.numel() + C4.numel())
    th = (torch.rand(K, dtype=torch.float64) - 0.5) * 1.6
    th0 = th.unsqueeze(0).expand(K, -1).contiguous()
    rz, _ = zero_tables(m4).decoder._field_scan(marks, dt, sz, th0)
    b0, a0 = d4.field_type_rates(th0), d4.field_type_rates(rz[:, 1])
    eye = torch.eye(K, dtype=torch.bool)
    out4["tables_off_change_of_other_types_max_abs_rel"] = float(((a0 / b0 - 1).abs())[~eye].max())
    OUT[f"row5_{tag}_mimic4"] = out4


# ----------------------------------------------------------------------------- row 6: kappa
def random_window(p0, B=2, N=300, rate=51.4, seed=9):
    g = torch.Generator().manual_seed(seed)
    types = torch.multinomial(p0.float().expand(B, -1), N, replacement=True, generator=g)
    marks = F.one_hot(types, K).double()
    dt = torch.empty(B, N, dtype=torch.float64).exponential_(rate, generator=g)
    dt = torch.round(dt / 1e-6) * 1e-6
    return types, marks, dt


@torch.no_grad()
def row6(tag, m3, m4):
    kappa = 1.7
    # ---- mimic3: kappa multiplies the rates = the gain s becomes kappa s
    d3 = m3.decoder
    n, Pm = d3.n, d3.P
    base = rates3(d3, torch.zeros(1, n, dtype=torch.float64)).squeeze(0)
    types, marks, dt = random_window(base / base.sum())
    g = torch.Generator().manual_seed(10)
    kick3 = d3.beta.double() * torch.randn(2, dt.shape[1], Pm, dtype=torch.float64, generator=g)
    right, left = d3._field_scan(marks, dt, kick3, None)
    lam = kappa * rates3(d3, left)
    comp = d3.closed_gap_compensators(right[:, :-1], dt, scale=kappa)
    m3k = copy.deepcopy(m3)
    with torch.no_grad():
        m3k.decoder.log_gain.add_(math.log(kappa))
    dk = m3k.decoder
    right_k, left_k = dk._field_scan(marks, dt, kick3, None)
    lam_k = rates3(dk, left_k)
    comp_k = dk.closed_gap_compensators(right_k[:, :-1], dt, scale=1.0)
    right_t, left_t = d3._field_scan(marks, kappa * dt, kick3, None)
    OUT[f"row6_{tag}_mimic3"] = {
        "kappa": kappa,
        "states_do_not_depend_on_gain_max_abs": float((right_k - right).abs().max()),
        "rates_kappa_s_vs_gain_kappa_s_rel": float((lam_k / lam - 1).abs().max()),
        "compensator_kappa_s_vs_gain_kappa_s_rel": float((comp_k / comp - 1).abs().max()),
        "states_under_stretched_gaps_differ_rel": float((left_t - left).abs().max() / left.abs().max()),
    }
    # ---- mimic4: kappa is the clock = a change of the time unit
    d4 = m4.decoder
    base = d4.field_type_rates(torch.zeros(1, K, dtype=torch.float64)).squeeze(0)
    types, marks, dt = random_window(base / base.sum())
    sz = d4.kick_unit.double() * torch.randn(2, dt.shape[1], K, dtype=torch.float64, generator=g)

    def run(dec, clock, gaps):
        old = dec.clock
        dec.clock = clock
        try:
            right, left = dec._field_scan(marks, gaps, sz, None)
            rates = dec.field_type_rates(left)
            comp = dec.closed_gap_compensators(right[:, :-1], gaps)
        finally:
            dec.clock = old
        own = rates.gather(-1, types.unsqueeze(-1)).squeeze(-1)
        return torch.tan(right), torch.tan(left), rates, comp, (torch.log(own) - comp).sum()

    rk, lk, rates_k, comp_k, ll_k = run(d4, kappa, dt)
    r1, l1, rates_1, comp_1, ll_1 = run(d4, 1.0, kappa * dt)
    m4p = copy.deepcopy(m4)                                   # the same model with tau / kappa and beta sqrt(kappa), clock 1
    with torch.no_grad():
        m4p.decoder.mem_raw.zero_()
        m4p.decoder.log_tau0.copy_(torch.log(m4.decoder.memories()) - math.log(kappa))
        m4p.decoder.ref_raw.zero_()
        m4p.decoder.log_ref0.copy_(torch.log(m4.decoder.reference_amplitudes()) + 0.5 * math.log(kappa))
    rp, lp, rates_p, comp_p, ll_p = run(m4p.decoder, 1.0, dt)
    r0_, l0_, rates_0, comp_0, ll_0 = run(d4, 1.0, dt)
    N = dt.numel()
    OUT[f"row6_{tag}_mimic4"] = {
        "kappa": kappa,
        "states_clock_kappa_vs_clock_1_at_stretched_gaps": float(((lk - l1).abs() / (1 + l1.abs())).max()),
        "rates_vs_kappa_times_rates_rel": float((rates_k / (kappa * rates_1) - 1).abs().max()),
        "compensator_vs_stretched_gaps_rel": float((comp_k / comp_1 - 1).abs().max()),
        "loglik_difference_minus_N_log_kappa": float(ll_k - ll_1 - N * math.log(kappa)),
        "same_as_tau_over_kappa_beta_sqrt_kappa_rates_rel": float((rates_p / rates_k - 1).abs().max()),
        "same_as_tau_over_kappa_beta_sqrt_kappa_comp_rel": float((comp_p / comp_k - 1).abs().max()),
        "rates_differ_from_kappa_times_clock_1_rates_same_gaps_rel": float((rates_k / (kappa * rates_0) - 1).abs().max()),
    }


# ----------------------------------------------------------------------------- order book statements
def gauss_panels(delta, panels=260, order=16):
    """Nodes and weights of a Gauss-Legendre rule on [0, delta], panels log-spaced from 1e-10."""
    import numpy as np
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.concatenate([[0.0], np.geomspace(1e-10, delta, panels)])
    a, b = edges[:-1], edges[1:]
    u = 0.5 * (b - a)[:, None] * x[None, :] + 0.5 * (b + a)[:, None]
    wt = 0.5 * (b - a)[:, None] * w[None, :]
    return torch.as_tensor(u.reshape(-1)), torch.as_tensor(wt.reshape(-1))


@torch.no_grad()
def order_book(tag, m3, m4):
    """Checks of the statements that the order book version of the note adds:
    compensators and pending arrivals in ratio coordinates, the activity as an
    even function of the flow state, the price pressure as a quadratic form,
    and the modes as exponentially weighted sums of past surprises."""
    torch.manual_seed(21)
    out3, out4 = {}, {}
    # ------------------------------------------------------------------ mimic3
    d3 = m3.decoder
    n, Pm, R = d3.n, d3.P, d3.R
    L, b, s, om, gam, A, C = parts3(d3)
    sig = d3.type_signs.double()
    psi = torch.randn(40, n, dtype=torch.float64) * torch.logspace(-3, 1, 40, dtype=torch.float64).unsqueeze(1)
    # (M7) against a quadrature of (M4) along (M2), and the pending arrivals s log(1 + |psi|^2)
    worst_q, worst_p = 0.0, 0.0
    for delta in (1e-4, 1e-2, 1.0, 50.0, 3e3):
        u, w = gauss_panels(delta)
        path = psi.unsqueeze(1) * torch.exp(-om.view(1, 1, n) * u.view(1, -1, 1))       # [40, U, n]
        E = path.pow(2).sum(-1)
        lam = s * ((gam * path.pow(2)).sum(-1) / (1 + E) + b.pow(2).sum())
        quad = (lam * w).sum(-1)
        E0, E1 = psi.pow(2).sum(-1), (psi * torch.exp(-om * delta)).pow(2).sum(-1)
        closed = s * (torch.log1p(E0) - torch.log1p(E1) + b.pow(2).sum() * delta)
        worst_q = max(worst_q, float((quad / closed - 1).abs().max()))
        if delta == 3e3:
            excess = quad - s * b.pow(2).sum() * delta
            worst_p = float((excess / (s * torch.log1p(E0)) - 1).abs().max())
    dec = d3.closed_gap_compensators(psi.unsqueeze(1), torch.full((40, 1), 1.0, dtype=torch.float64), scale=1.0).squeeze(1)
    closed1 = s * (torch.log1p(psi.pow(2).sum(-1)) - torch.log1p((psi * torch.exp(-om)).pow(2).sum(-1)) + b.pow(2).sum())
    out3["M7_vs_quadrature_of_M4_rel"] = worst_q
    out3["M7_vs_decoder_rel"] = float((dec / closed1 - 1).abs().max())
    out3["pending_arrivals_s_log_1_plus_psi2_vs_quadrature_rel"] = worst_p
    # the total rate is even in psi, a type rate is not
    r_plus, r_minus = rates3(d3, psi), rates3(d3, -psi)
    odd = 4.0 * s * b * (psi @ L.t()) / (1 + psi.pow(2).sum(-1, keepdim=True))
    out3["total_rate_psi_vs_minus_psi_rel"] = float((r_plus.sum(-1) / r_minus.sum(-1) - 1).abs().max())
    out3["type_rate_difference_vs_4_s_beta_l_psi_rel"] = float(((r_plus - r_minus) - odd).abs().max() / odd.abs().max())
    # price pressure = sum of signed type rates = a quadratic form over 1 + |psi|^2
    Msig = L.t() @ (sig.unsqueeze(1) * L)
    wsig = L.t() @ (sig * b)
    press = s * ((torch.einsum("bi,ij,bj->b", psi, Msig, psi) + 2 * psi @ wsig) / (1 + psi.pow(2).sum(-1)) + (sig * b * b).sum())
    out3["price_pressure_formula_vs_decoder_rel_to_total"] = float(((r_plus * sig).sum(-1) - press).abs().max() / r_plus.sum(-1).max())
    out3["signed_types"] = [int((sig > 0).sum()), int((sig < 0).sum())]
    out3["pressure_at_the_empty_state_over_baseline"] = float(s * (sig * b * b).sum() / (s * b.pow(2).sum()))
    # every mode = exponentially weighted sum of past surprises, each later arrival multiplying it by its click factor
    base = rates3(d3, torch.zeros(1, n, dtype=torch.float64)).squeeze(0)
    types, marks, dt = random_window(base / base.sum(), B=2, N=300)
    g = torch.Generator().manual_seed(22)
    kick3 = d3.beta.double() * torch.randn(2, dt.shape[1], Pm, dtype=torch.float64, generator=g)
    right, left = d3._field_scan(marks, dt, kick3, None)
    lam = rates3(d3, left)
    p = lam / lam.sum(-1, keepdim=True)                                                  # [B, N, K]
    surprise = marks - p
    jump = torch.cat([surprise @ A, (surprise @ C) * kick3], dim=-1)                     # [B, N, n]
    f = torch.stack([d3.click_factors(left[:, i], types[:, i]) for i in range(dt.shape[1])], dim=1)   # [B, N]
    t = torch.cumsum(dt, dim=1)
    N = dt.shape[1]
    logf = torch.log(f.abs())
    sgn = torch.sign(f)
    tail_log = torch.flip(torch.cumsum(torch.flip(logf, [1]), 1), [1]) - logf            # sum over k > i of log |f_k|
    tail_sgn = torch.flip(torch.cumprod(torch.flip(sgn, [1]), 1), [1]) * sgn             # product over k > i of sign f_k
    weight = tail_sgn * torch.exp(tail_log)                                              # [B, N]
    age = (t[:, -1:] - t).unsqueeze(-1)                                                  # [B, N, 1]
    recon = (jump * weight.unsqueeze(-1) * torch.exp(-om.view(1, 1, n) * age)).sum(1)    # [B, n]
    out3["modes_vs_weighted_sum_of_past_surprises_rel"] = float((recon - right[:, -1]).abs().max() / right[:, -1].abs().max())
    exp_sign = (p * sig).sum(-1)                                                         # expected direction before each arrival
    own_sign = sig[types]
    flow = ((own_sign - exp_sign) * weight).unsqueeze(-1) * torch.exp(-om[:R].view(1, 1, R) * age)
    alpha = d3.alpha.double().reshape(-1)                                                # one starting size per channel mode
    recon_z = alpha * flow.sum(1)
    out3["channel_modes_vs_alpha_times_weighted_signed_flow_rel"] = float(
        (recon_z - right[:, -1, :R]).abs().max() / right[:, -1, :R].abs().max())
    out3["table_A_is_alpha_times_direction"] = bool(torch.allclose(A, sig.unsqueeze(1) * alpha.expand(R).unsqueeze(0)))
    out3["alpha_min_max"] = [float(alpha.min()), float(alpha.max())]
    out3["click_factor_min_max_in_the_window"] = [float(f.min()), float(f.max())]
    OUT[f"orderbook_{tag}_mimic3"] = out3
    # ------------------------------------------------------------------ mimic4
    d4 = m4.decoder
    P, A4, C4 = parts4(d4)
    q, bb, gm, omg = P.q, P.b, P.sg ** 2, P.om
    out4["q2_vs_2_beta2_tau_rel"] = float((q * q / (2 * bb * bb / omg) - 1).abs().max())
    th = (torch.rand(40, K, dtype=torch.float64) - 0.5) * 2.9
    xi = torch.tan(th)
    worst_q, worst_c, worst_n = 0.0, 0.0, 0.0
    for delta in (1e-3, 0.1, 5.0, 200.0):
        u, w = gauss_panels(delta)
        a = torch.exp(-omg.view(1, 1, K) * u.view(1, -1, 1))                             # [1, U, K]
        cu = 1.0 - q * xi.unsqueeze(1) * (1 - a)
        xu = xi.unsqueeze(1) * a
        lam = bb ** 2 + gm * (xu * xu + q * cu * xu) / (cu * cu + xu * xu)               # (N1) along (N3), [40, U, K]
        quad = (lam * w.view(1, -1, 1)).sum(1)                                           # [40, K]
        aD = torch.exp(-omg * delta)
        closed = bb ** 2 * delta - torch.log(((1 - q * xi * (1 - aD)) ** 2 + (xi * aD) ** 2) / (1 + xi * xi))
        worst_q = max(worst_q, float((quad / closed - 1).abs().max()))
        dec = d4.closed_gap_compensators(th.unsqueeze(1), torch.full((40, 1), delta, dtype=torch.float64)).squeeze(1)
        worst_c = max(worst_c, float((dec / closed.sum(-1) - 1).abs().max()))
        # pending arrivals N_e = log[(1 + xi^2) / (1 - q xi)^2] fall by the arrivals above the baseline
        pend0 = torch.log((1 + xi * xi) / (1 - q * xi) ** 2)
        xiD = xi * aD / (1 - q * xi * (1 - aD))
        pendD = torch.log((1 + xiD * xiD) / (1 - q * xiD) ** 2)
        resid = (quad - bb ** 2 * delta) - (pend0 - pendD)
        worst_n = max(worst_n, float((resid.abs() / (1 + pend0.abs())).max()))
    out4["N4_ratio_form_vs_quadrature_of_N1_rel"] = worst_q
    out4["N4_ratio_form_vs_decoder_rel"] = worst_c
    out4["pending_arrivals_fall_by_the_excess_arrivals_abs"] = worst_n
    stored = d4.stored_arrivals(th)
    pend = torch.log((1 + xi * xi) / (1 - q * xi) ** 2).sum(-1)
    out4["pending_arrivals_vs_decoder_rel"] = float((stored / pend - 1).abs().max())
    top = bb ** 2 * (torch.sqrt(1 + 1 / q ** 2) + 1 / q) ** 2
    m_e = bb ** 2 / omg                                                                  # baseline arrivals of a type in its own memory
    top_m = bb ** 2 * (torch.sqrt(1 + 1 / (2 * m_e)) + 1 / torch.sqrt(2 * m_e)) ** 2
    out4["ceiling_in_terms_of_baseline_arrivals_per_memory_rel"] = float((top_m / top - 1).abs().max())
    out4["baseline_arrivals_per_memory_min_median_max"] = q5(m_e)
    out4["ceiling_over_baseline_min_median_max"] = q5(top / bb ** 2)
    OUT[f"orderbook_{tag}_mimic4"] = out4


# ----------------------------------------------------------------------------- the scheme (rules D1 to D4)
@torch.no_grad()
def scheme(tag, d3, d4):
    """The four rules of the scheme, applied to the arrival operators D_e = L_e + beta_e I of the two
    models with matrix exponentials, against the rules of the code (M2, M3h, M6h, M7; N1, N3, N5, N4)."""
    torch.manual_seed(31)
    out3, out4 = {}, {}
    # ---- mimic3: one pool, configurations = calm + 18 modes
    L, b, s, om, gam, A, C = parts3(d3)
    n = d3.n
    I = torch.eye(n + 1, dtype=torch.float64)
    Lop = torch.zeros(K, n + 1, n + 1, dtype=torch.float64)
    Lop[:, 0, 1:] = L                                                    # L_e = |calm><l_e|
    Dop = Lop + b.view(K, 1, 1) * I
    gen = -(torch.einsum("e,eij->ij", b, Lop) + 0.5 * torch.einsum("eki,ekj->ij", Lop, Lop) + 0.5 * b.pow(2).sum() * I)
    drain = -0.5 * torch.einsum("eki,ekj->ij", Dop, Dop)
    turn = -0.5 * torch.einsum("e,eij->ij", b, Lop - Lop.transpose(1, 2))
    out3["D3_generator_vs_drain_plus_turn_rel"] = float((gen - drain - turn).abs().max() / gen.abs().max())
    out3["turn_term_max_abs_over_generator"] = float(turn.abs().max() / gen.abs().max())
    psi = 0.4 * torch.randn(n, dtype=torch.float64)
    Psi0 = torch.cat([torch.ones(1, dtype=torch.float64), psi])
    rho = (Dop @ Psi0).pow(2).sum(-1) / Psi0.pow(2).sum()
    out3["D1_vs_M3h_rel"] = float((s * rho / rates3(d3, psi.unsqueeze(0)).squeeze(0) - 1).abs().max())
    f = d3.click_factors(psi.unsqueeze(0).expand(K, -1).contiguous(), torch.arange(K))
    after = Dop @ Psi0                                                   # [K, 19]
    out3["D2_vs_M6h_max_abs"] = float((after[:, 1:] / after[:, :1] - f.unsqueeze(1) * psi).abs().max())
    w2, w7, wl = 0.0, 0.0, 0.0
    for u in (1e-6, 1e-3, 0.05, 2.0):
        Psi = torch.linalg.matrix_exp(gen * u) @ Psi0
        w2 = max(w2, float((Psi[1:] / Psi[0] - psi * torch.exp(-om * u)).abs().max()))
        surv = Psi.pow(2).sum() / Psi0.pow(2).sum()                      # probability that one source stays silent
        E0, E1 = psi.pow(2).sum(), (psi * torch.exp(-om * u)).pow(2).sum()
        comp1 = torch.log1p(E0) - torch.log1p(E1) + b.pow(2).sum() * u   # (M7) over kappa s
        w7 = max(w7, float((-torch.log(surv) / comp1 - 1).abs()))
        wl = max(wl, float((2 * Psi @ (gen @ Psi) / (-(Dop @ Psi).pow(2).sum()) - 1).abs()))   # d|Psi|^2/du against -sum |D_e Psi|^2
    out3["D3_vs_M2_max_abs"] = w2
    out3["minus_log_surviving_weight_vs_M7_rel"] = w7
    out3["Lemma_1_derivative_of_the_weight_rel"] = wl
    out3["Lemma_1_generator_plus_transpose_vs_minus_sum_DtD_rel"] = float(
        (gen + gen.t() + torch.einsum("eki,ekj->ij", Dop, Dop)).abs().max() / gen.abs().max())
    OUT[f"scheme_{tag}_mimic3"] = out3
    # ---- mimic4: 68 pools, configurations of a pool = calm + excited
    P, A4, C4 = parts4(d4)
    th = (torch.rand(K, dtype=torch.float64) - 0.5) * 2.6
    c0, x0 = torch.cos(th), torch.sin(th)
    xi = torch.tan(th)
    w1, w5, w3, w4 = 0.0, 0.0, 0.0, 0.0
    rates = d4.field_type_rates(th.unsqueeze(0)).squeeze(0)
    turn_max = 0.0
    for e in range(K):
        be, sg, ome, qe = float(P.b[e]), float(P.sg[e]), float(P.om[e]), float(P.q[e])
        Lm = torch.tensor([[0.0, sg], [0.0, 0.0]], dtype=torch.float64)
        Dm = Lm + be * torch.eye(2, dtype=torch.float64)
        g2 = -(be * Lm + 0.5 * Lm.t() @ Lm + 0.5 * be * be * torch.eye(2, dtype=torch.float64))
        turn_max = max(turn_max, float((0.5 * be * (Lm - Lm.t())).abs().max()))
        v0 = torch.stack([c0[e], x0[e]])
        w1 = max(w1, abs(float((Dm @ v0).pow(2).sum() / v0.pow(2).sum() / rates[e]) - 1))
        va = Dm @ v0
        w5 = max(w5, abs(float(va[1] / va[0]) - float(xi[e] / (1 + 2 * xi[e] / qe))) / (1 + abs(float(va[1] / va[0]))))
        for u in (1e-3, 0.3, 20.0):
            a = math.exp(-ome * u)
            v = torch.linalg.matrix_exp(g2 * u) @ v0
            closed = float(xi[e]) * a / (1 - qe * float(xi[e]) * (1 - a))
            w3 = max(w3, abs(float(v[1] / v[0]) - closed) / (1 + abs(closed)))
            comp = be * be * u - math.log(((1 - qe * float(xi[e]) * (1 - a)) ** 2 + (float(xi[e]) * a) ** 2) / (1 + float(xi[e]) ** 2))
            w4 = max(w4, abs(-math.log(float(v.pow(2).sum() / v0.pow(2).sum())) / comp - 1))
    out4["D1_vs_N1_rel"] = w1
    out4["D2_vs_N5"] = w5
    out4["D3_vs_N3"] = w3
    out4["minus_log_surviving_weight_vs_N4_rel"] = w4
    out4["turn_term_largest_entry"] = turn_max
    OUT[f"scheme_{tag}_mimic4"] = out4


def toy_market():
    """A market with two event types, buy and sell, in both arrangements (section 3.6 of the note).

    mimic3 form: one pool with one mode (memory 1 s) that is released half as buys and half as sells with
    opposite signs, 10 sources, background 5 per second per type.  mimic4 form: one pool per type, memory
    1 s, background 5 per second per type.  Every number is computed from the arrival operators with
    matrix exponentials and compared with the closed rules."""
    tau, s = 1.0, 10.0
    gam, om = 2.0 / tau, 1.0 / tau
    b0 = math.sqrt(5.0 / s)
    Q = torch.tensor([1.0, -1.0], dtype=torch.float64) / math.sqrt(2.0)          # buy, sell
    l = Q * math.sqrt(gam)
    I2 = torch.eye(2, dtype=torch.float64)
    Dop = [torch.tensor([[b0, float(l[e])], [0.0, b0]], dtype=torch.float64) for e in range(2)]
    Lop = [D - b0 * I2 for D in Dop]
    gen = -(sum(b0 * L for L in Lop) + 0.5 * sum(L.t() @ L for L in Lop) + 0.5 * 2 * b0 * b0 * I2)

    def rates3(psi):
        v = torch.tensor([1.0, psi], dtype=torch.float64)
        return [s * float((D @ v).pow(2).sum() / v.pow(2).sum()) for D in Dop]

    def closed3(psi):
        return [s * ((b0 + float(l[e]) * psi) ** 2 + b0 * b0 * psi * psi) / (1 + psi * psi) for e in range(2)]

    def click3(psi, e):
        v = Dop[e] @ torch.tensor([1.0, psi], dtype=torch.float64)
        return float(v[1] / v[0])

    def row3(label, psi):
        r, c = rates3(psi), closed3(psi)
        assert max(abs(a - b) for a, b in zip(r, c)) < 1e-12
        return {"state": label, "psi": psi, "buy_per_s": r[0], "sell_per_s": r[1], "activity_per_s": r[0] + r[1],
                "net_buy_minus_sell_per_s": r[0] - r[1], "pending_arrivals": s * math.log1p(psi * psi)}

    a_tab = 0.5                                                                   # table A = (a, -a): a buy writes +a, a sell -a
    psi1 = a_tab * (1 - 0.5) - a_tab * (0 - 0.5)                                  # calm market, mix (1/2, 1/2): A^T (1_buy - p)
    u = 0.05
    v = torch.linalg.matrix_exp(gen * u) @ torch.tensor([1.0, psi1], dtype=torch.float64)
    psi2 = float(v[1] / v[0])
    assert abs(psi2 - psi1 * math.exp(-om * u)) < 1e-12
    surv1 = float(v.pow(2).sum() / (1 + psi1 * psi1))                             # one source silent for u
    comp = s * (math.log((1 + psi1 ** 2) / (1 + psi2 ** 2)) + 2 * b0 * b0 * u)
    assert abs(-s * math.log(surv1) - comp) < 1e-10
    rows3 = [row3("calm", 0.0), row3("a buy arrives in the calm market", psi1), row3("mirror image: a sell arrives", -psi1),
             row3("then 50 ms without an arrival", psi2),
             row3("then a buy arrives (click only)", click3(psi2, 0)), row3("or a sell arrives (click only)", click3(psi2, 1))]
    r_buy, r_sell = float(l[0]) * psi2 / b0, float(l[1]) * psi2 / b0
    one = lambda psi: [x / s for x in rates3(psi)]                                # rates of one source
    pooled = {}
    for name, e in (("buy", 0), ("sell", 1)):                                     # s sources, the arrival belongs to one of them
        pc = click3(psi2, e)
        pooled[f"after_a_{name}_buy_sell_per_s"] = [one(pc)[k] + (s - 1) * one(psi2)[k] for k in range(2)]
    assert abs(click3(psi2, 0) - psi2 / (1 + r_buy)) < 1e-12 and abs(click3(psi2, 1) - psi2 / (1 + r_sell)) < 1e-12
    toy3 = {"sources": s, "memory_s": tau, "background_per_type_per_s": s * b0 * b0, "release_rate_of_the_mode_per_s": gam,
            "share_released_as_buy": float(Q[0] ** 2), "rows": rows3,
            "expected_arrivals_in_the_50_ms": comp, "probability_of_50_ms_without_an_arrival": math.exp(-comp),
            "click_r_buy_sell": [r_buy, r_sell],
            "if_the_click_reached_one_source_only": pooled,
            "ceiling_and_floor_of_a_type_per_s": [s * b0 * b0 * (math.sqrt(1 + (float(l[0].abs()) / (2 * b0)) ** 2) + sg * float(l[0].abs()) / (2 * b0)) ** 2
                                                  for sg in (1, -1)]}
    # ---- mimic4 form
    be = math.sqrt(5.0)
    sg4 = math.sqrt(gam)
    q = 2 * be / sg4
    D4 = torch.tensor([[be, sg4], [0.0, be]], dtype=torch.float64)
    L4 = D4 - be * I2
    g4 = -(be * L4 + 0.5 * L4.t() @ L4 + 0.5 * be * be * I2)

    def rate4(xi):
        v = torch.tensor([1.0, xi], dtype=torch.float64)
        r = float((D4 @ v).pow(2).sum() / v.pow(2).sum())
        assert abs(r - (be * be + gam * xi * (xi + q) / (1 + xi * xi))) < 1e-12
        return r

    def decay4(xi, u):
        v = torch.linalg.matrix_exp(g4 * u) @ torch.tensor([1.0, xi], dtype=torch.float64)
        a = math.exp(-om * u)
        assert abs(float(v[1] / v[0]) - xi * a / (1 - q * xi * (1 - a))) < 1e-12
        return float(v[1] / v[0])

    def click4(xi):
        v = D4 @ torch.tensor([1.0, xi], dtype=torch.float64)
        assert abs(float(v[1] / v[0]) - xi / (1 + 2 * xi / q)) < 1e-12
        return float(v[1] / v[0])

    def row4(label, xb, xs):
        rb, rs = rate4(xb), rate4(xs)
        return {"state": label, "xi_buy": xb, "xi_sell": xs, "buy_per_s": rb, "sell_per_s": rs, "activity_per_s": rb + rs,
                "net_buy_minus_sell_per_s": rb - rs,
                "pending_arrivals": math.log((1 + xb * xb) / (1 - q * xb) ** 2) + math.log((1 + xs * xs) / (1 - q * xs) ** 2)}

    a4 = 0.4                                                                      # table A = a times the identity
    kb, ks = a4 * (1 - 0.5), a4 * (0 - 0.5)                                       # kicks of a buy in the calm market
    xb2, xs2 = decay4(kb, u), decay4(ks, u)
    comp4 = sum(be * be * u - math.log(((1 - q * x * (1 - math.exp(-om * u))) ** 2 + (x * math.exp(-om * u)) ** 2) / (1 + x * x))
                for x in (kb, ks))
    rows4 = [row4("calm", 0.0, 0.0), row4("a buy arrives in the calm market", kb, ks), row4("mirror image: a sell arrives", ks, kb),
             row4("then 50 ms without an arrival", xb2, xs2),
             row4("then a buy arrives (click only)", click4(xb2), xs2), row4("or a sell arrives (click only)", xb2, click4(xs2))]
    toy4 = {"memory_s": tau, "background_per_type_per_s": be * be, "q": q, "baseline_arrivals_per_memory": be * be * tau,
            "rows": rows4, "expected_arrivals_in_the_50_ms": comp4, "probability_of_50_ms_without_an_arrival": math.exp(-comp4),
            "ceiling_and_floor_of_a_type_per_s": [be * be * (math.sqrt(1 + 1 / q ** 2) + sg / q) ** 2 for sg in (1, -1)]}
    OUT["toy_market_mimic3_form"] = toy3
    OUT["toy_market_mimic4_form"] = toy4


def main():
    m3s = build("mimic3_btc_s1_config.json")
    m4s = build("mimic4_btc_s1_config.json")
    variants = {"start": (m3s, m4s), "generic": (generic3(m3s), generic4(m4s))}
    for tag, (m3, m4) in variants.items():
        row1_identities(tag, m3.decoder)
        row1_jacobians(tag, m3.decoder, m4.decoder)
        row2(tag, m3.decoder, m4.decoder)
        row3(tag, m3.decoder, m4.decoder)
        row4(tag, m3, m4)
        row5(tag, m3, m4)
        row6(tag, m3, m4)
        order_book(tag, m3, m4)
        scheme(tag, m3.decoder, m4.decoder)
    row3_copies(m3s.decoder)
    toy_market()
    say(json.dumps(OUT, indent=1))
    with open(os.path.join(HERE, "mimic3_mimic4_table_checks.json"), "w") as fh:
        json.dump(OUT, fh, indent=1)


if __name__ == "__main__":
    main()
