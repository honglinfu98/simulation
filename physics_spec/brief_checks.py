"""Numeric tests T1-T9 of the cross-check brief, run against the repo's
SS2P2InterferenceDecoder.  Read-only with respect to the repo.
Run from the repo root:  PYTHONPATH=. python3 physics_spec/brief_checks.py
T5-T9 use the 62-type vocabulary of the brief; set BRIEF_EVENT_TYPES=68 for the 68-type one.
Results are in physics_spec/crosscheck_report.md.
"""
import math

import torch
import torch.nn.functional as F
from scipy.integrate import quad as scipy_quad

from volume_set_mtpp.models.volume_set_mtpp import create_volume_set_mtpp

torch.set_printoptions(precision=6, sci_mode=False)
DEV = torch.device("cpu")
LN2 = math.log(2.0)


def build(K, signs, memories, mode="full", seed=0, cap=14.0, rate=40.0, hidden=16,
          quad=True, double=True, scan=True, **extra):
    torch.manual_seed(seed)
    cfg = dict(channel_embedding_size=16, time_embedding_size=16, recurrent_hidden_size=hidden,
               decoder_type="ss2p2i", s2p2_layers=2, s2p2_scan=scan, s2p2_readout="output",
               ss2p2_wnorm_cap=cap, target_rate=rate, mark_head="categorical",
               intf_mode=mode, intf_memories=list(memories), intf_q0=0.06,
               intf_signed_fraction=0.2, intf_type_signs=signs,
               quad_compensator=quad, quad_nodes=8, quad_nodes_eval=32,
               count_untyped_arrivals=True)
    cfg.update(extra)
    m = create_volume_set_mtpp(K, cfg, DEV, use_volume=False)
    return m.double() if double else m


def hdr(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# --------------------------------------------------------------------------- T1 / T3 / T4
hdr("T1  trace (R=1, omega=0.5, buy +0.5 / sell -0.5, w=b=0, sigma=40/ln2, z_max=14)")
exp_rows = [  # t, read, Z, q, D, rate_q, rate_D
    (0.0, "before", 0.000000, 0.000000, 0.000000, 40.0000, 40.0000),
    (0.0, "after", 0.500000, 0.250000, 0.250000, 47.6631, 47.6631),
    (0.5, "before", 0.389400, 0.151633, 0.151633, 44.5409, 44.5409),
    (0.5, "after", 0.889400, 0.791033, 0.401633, 67.2250, 52.7445),
    (1.0, "before", 0.692666, 0.479786, 0.243603, 55.4885, 47.4559),
    (1.0, "after", 1.192666, 1.422452, 0.493603, 94.5522, 55.9823),
    (1.5, "before", 0.928849, 0.862760, 0.299385, 70.1046, 49.2825),
    (1.5, "after", 0.428849, 0.183911, 0.549385, 45.5502, 58.0022),
    (3.5, "no event", 0.157765, 0.024890, 0.074351, 40.7226, 42.1852),
]


def t1_model(mode):
    m = build(2, [1.0, -1.0], (2.0,), mode=mode)
    d = m.decoder
    with torch.no_grad():
        d.rate_w.weight.zero_(); d.rate_w.bias.zero_()
        d.mark[-1].weight.zero_(); d.mark[-1].bias.zero_()         # p = (1/2, 1/2)
        d.amp_raw.zero_()
        d.amp_raw[0, 0] = 0.5 / d.alpha[0]
        d.amp_raw[1, 0] = -0.5 / d.alpha[0]
        d.raw_scale.copy_(torch.log(torch.expm1(torch.tensor(40.0 / LN2, dtype=torch.float64))))
    return m


types = torch.tensor([[0, 0, 0, 1]])
marks = F.one_hot(types, 2).double()
ts = torch.tensor([[0.0, 0.5, 1.0, 1.5]], dtype=torch.float64)
got = {}
for mode in ("full", "self"):
    m = t1_model(mode); d = m.decoder; H, R = d.recurrent_hidden_size, d.R
    with torch.no_grad():
        right, left = d.get_states_and_event_left_states(marks, ts)
        lam_before = d.ground_intensity(left)[0]
        lam_after = d.ground_intensity(d.hidden_from_right(right[:, 1:], torch.zeros(1, 4, 1, dtype=torch.float64)))[0, :, 0]
        h35 = d.get_hidden_h(right, ts, torch.tensor([[3.5]], dtype=torch.float64))
        lam35 = d.ground_intensity(h35)[0, 0]
    rows = []
    for i in range(4):
        rows.append((float(left[0, i, H]), float(left[0, i, H + R]), float(lam_before[i])))
        rows.append((float(right[0, i + 1, -2 * R]), float(right[0, i + 1, -R]), float(lam_after[i])))
    rows.append((float(h35[0, 0, H]), float(h35[0, 0, H + R]), float(lam35)))
    got[mode] = rows
    if mode == "full":
        sigma = float(F.softplus(d.raw_scale)); print(f"sigma = {sigma:.5f}   omega = {d.omega.tolist()}   "
                                                      f"A = {d.amplitudes().t().tolist()}")
print(f"{'t':>4} {'read':>9} | {'Z got':>9} {'Z exp':>9} | {'q got':>9} {'q exp':>9} | {'D got':>9} {'D exp':>9} | "
      f"{'rate(q) got':>11} {'exp':>8} | {'rate(D) got':>11} {'exp':>8}")
worst_state = worst_rate = 0.0
for k, e in enumerate(exp_rows):
    Z, D, lq = got["full"][k]; _, _, lD = got["self"][k]
    q = Z * Z
    worst_state = max(worst_state, abs(Z - e[2]), abs(q - e[3]), abs(D - e[4]))
    worst_rate = max(worst_rate, abs(lq - e[5]), abs(lD - e[6]))
    print(f"{e[0]:>4} {e[1]:>9} | {Z:9.6f} {e[2]:9.6f} | {q:9.6f} {e[3]:9.6f} | {D:9.6f} {e[4]:9.6f} | "
          f"{lq:11.4f} {e[5]:8.4f} | {lD:11.4f} {e[6]:8.4f}")
print(f"max |state - expected| = {worst_state:.2e} (tol 1e-5, table printed to 6 dp)   "
      f"max |rate - expected| = {worst_rate:.2e} (tol 1e-3)")

# log-likelihood uses the "before" rates
m = t1_model("full"); m.eval(); d = m.decoder
batch = {"input_times": torch.tensor([[0.0, 0.5, 0.5, 0.5]], dtype=torch.float64), "input_marks": marks,
         "target_time": torch.tensor([2.0], dtype=torch.float64), "target_marks": torch.zeros(1, 2, dtype=torch.float64)}
with torch.no_grad():
    _, met = m.compute_loss(batch, DEV)
want = sum(math.log(x) for x in (40.0, 44.5409, 55.4885, 70.1046))
print(f"compute_loss log_time_lik (4 events) = {met['log_time_lik']:.6f}   sum log(before rates, brief) = {want:.6f}   "
      f"sum log(after rates) would be {sum(math.log(x) for x in (47.6631, 67.2250, 94.5522, 45.5502)):.6f}")
print(f"compute_loss target log lambda(3.5)  = {met['target_time_lik']:.6f}   log(40.7226) = {math.log(40.7226):.6f}")
print(f"compute_loss mark log-lik (4 events) = {met['set_log_lik_input']:.6f}   4 log(1/2) = {4 * math.log(0.5):.6f}")


# compensator on the same trace against adaptive integration of the closed form
def lam_closed(Zplus, u, sigma=40.0 / LN2, c=14.0, om=0.5):
    q = (Zplus * math.exp(-om * u)) ** 2
    z = c - math.log1p(math.exp(c - q))
    return sigma * math.log1p(math.exp(z))


Zp = [0.0, 0.5, 0.8894003915357025, 1.1926659075960333, 0.42884918310296545]   # state at the start of each gap
gaps = [0.0, 0.5, 0.5, 0.5, 2.0]
ref = sum(scipy_quad(lambda u, z=z: lam_closed(z, u), 0.0, g)[0] for z, g in zip(Zp, gaps) if g > 0)
m.train()
with torch.no_grad():
    _, met8 = m.compute_loss(batch, DEV)
print(f"integral of lambda over [0, 3.5]: adaptive reference {ref:.6f}   code, 32 nodes (eval) {met['survival_term']:.6f}   "
      f"code, 8 nodes (train) {met8['survival_term']:.6f}")

hdr("T3  interference identity just after the sell")
m = t1_model("full"); d = m.decoder
with torch.no_grad():
    right, left = d.get_states_and_event_left_states(marks, ts)
    J = d._jumps(marks, left[..., :d.recurrent_hidden_size])[0, :, 0]
Zf, Df = float(right[0, -1, -2]), float(right[0, -1, -1])
t = 1.5; tt = ts[0].tolist(); om = 0.5
brute = 2 * sum(float(J[i]) * float(J[j]) * math.exp(-om * (2 * t - tt[i] - tt[j]))
                for i in range(4) for j in range(i + 1, 4))
print(f"J = {J.tolist()}")
print(f"q - D (code)      = {Zf * Zf - Df:.6f}\nbrute-force pairs = {brute:.6f}\nexpected          = -0.365474")

hdr("T2  centering (R=2, 3 types)")
m = build(3, [1.0, -1.0, 0.0], (2.0, 20.0)); d = m.decoder
A_brief = torch.tensor([[0.08, -0.08, 0.0], [0.03, 0.03, -0.05]], dtype=torch.float64)       # [R, 3]
p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
with torch.no_grad():
    d.amp_raw.copy_(A_brief.t() / d.alpha)
    d.mark[-1].weight.zero_(); d.mark[-1].bias.copy_(torch.log(p))
    u = torch.randn(1, 3, d.recurrent_hidden_size, dtype=torch.float64)
    Jm = d._jumps(F.one_hot(torch.tensor([[0, 1, 2]]), 3).double(), u)[0]                     # [3, R]
    p_code = torch.softmax(d.mark(u), dim=-1)[0, 0]
    A_code = d.amplitudes()
print(f"p (mark head)   = {p_code.tolist()}")
print(f"abar = a_e - J(e), per e: {[(A_code[e] - Jm[e]).tolist() for e in range(3)]}   expected [0.016, 0.014]")
for e, want in enumerate(([0.064, 0.016], [-0.096, 0.016], [-0.016, -0.064])):
    print(f"J(e={e}) = {[round(x, 9) for x in Jm[e].tolist()]}   expected {want}")
print(f"sum_e p_e J(e)  = {(p_code.unsqueeze(1) * Jm).sum(0).tolist()}   expected [0, 0]")

hdr("T4  ceiling")
m = t1_model("full"); d = m.decoder; H = d.recurrent_hidden_size
lo, hi = d.rate_bounds()
print(f"rate_bounds() ceiling = {hi:.4f} (expected 807.9093)   ceiling / neutral rate = {hi / 40.0:.4f} (expected 20.1977)")
print(f"exact double: sigma*softplus(14) = {40.0 / LN2 * math.log1p(math.exp(14.0)):.6f}")
for label, mm in (("float64", m), ("float32", t1_model("full").float())):
    dd = mm.decoder; dt_ = next(dd.parameters()).dtype
    for mode in ("full", "self"):
        dd.mode = mode
        for zraw in (1e6, 1e30, 1e60, float("inf")):
            if label == "float32" and zraw == 1e60:
                continue
            h = torch.zeros(1, 1, H + 2, dtype=dt_)
            h[..., H] = math.sqrt(zraw) if math.isfinite(zraw) else float("inf")
            h[..., H + 1] = zraw
            with torch.no_grad():
                lam = float(dd.ground_intensity(h))
                zr = float(dd._pre_activation(h))
            print(f"  {label} mode={mode:4s} z_raw={zr:9.3e} -> rate {lam:.6f}  finite={math.isfinite(lam)}  "
                  f"rate - rate_bounds() = {lam - dd.rate_bounds()[1]:+.2e}  (rate - 807.9093 = {lam - 807.9093:+.2e})")

# --------------------------------------------------------------------------- full-vocabulary model helpers
# The brief's vocabulary has 62 types.  The loader's default became 68 on 2026-11-20, so the size is
# named here: BRIEF_EVENT_TYPES=68 runs the same checks on the 68-type vocabulary.
import os
K = int(os.environ.get("BRIEF_EVENT_TYPES", "62"))
from volume_set_mtpp.training.data_loader import _fixed_bfnx_event_names
from volume_set_mtpp.models.ss2p2i_decoder import price_direction_signs
NAMES = _fixed_bfnx_event_names(K)
print(f"\nvocabulary: {K} types, {sum(1 for s in price_direction_signs(NAMES).tolist() if s != 0)} with s_e != 0")
SIGNS = price_direction_signs(NAMES).tolist()
MO_B, MO_A = NAMES.index("MO_b_L1"), NAMES.index("MO_a_L1")


def stream(B, N, seed, rate=40.0, untyped=0.05, multi=0.05):
    g = torch.Generator().manual_seed(seed)
    dt = torch.empty(B, N, dtype=torch.float64).exponential_(rate, generator=g)
    dt[:, ::7] *= 30.0
    dt[:, 5] = 0.0
    types = torch.randint(0, K, (B, N), generator=g)
    types[:, ::3] = torch.where(torch.rand(B, (N + 2) // 3, generator=g) < 0.5, MO_A, MO_B)
    mk = F.one_hot(types, K).double()
    mk[torch.rand(B, N, generator=g) < untyped] = 0.0
    ex = (torch.rand(B, N, generator=g) < multi).double().unsqueeze(-1) * \
        F.one_hot(torch.randint(0, K, (B, N), generator=g), K).double()
    mk = torch.where(mk.sum(-1, keepdim=True) > 0, (mk + ex).clamp(max=1.0), mk)
    return mk, dt


def big(m, amp=3.0):
    """Make every part of the model matter: amplitudes on every type, a live backbone term."""
    d = m.decoder
    with torch.no_grad():
        d.amp_raw.mul_(amp).add_(0.7 * torch.randn_like(d.amp_raw))
        d.rate_w.weight.mul_(4.0)
        d.mark[-1].weight.mul_(3.0)
    return m


hdr("T5  left limit: change the type of event i only")
for scan in (True, False):
    m = big(build(K, SIGNS, (2.0, 20.0, 200.0), seed=3, scan=scan)); d = m.decoder; H, R = d.recurrent_hidden_size, d.R
    mk, dt = stream(2, 40, seed=11); ts_ = dt.cumsum(1)
    i = 18
    mk[:, i] = F.one_hot(torch.tensor(MO_A), K).double()
    for label, new in (("MO_a -> MO_b", F.one_hot(torch.tensor(MO_B), K).double()),
                       ("MO_a -> LO_b_L1", F.one_hot(torch.tensor(0), K).double()),
                       ("MO_a -> untyped", torch.zeros(K, dtype=torch.float64))):
        mk2 = mk.clone(); mk2[:, i] = new
        with torch.no_grad():
            out = []
            for mm in (mk, mk2):
                r, l = d.get_states_and_event_left_states(mm, ts_)
                lam = d.ground_intensity(l)
                pp = torch.softmax(d.mark_score(l), dim=-1)
                abar = pp @ d.amplitudes()
                out.append((lam, pp, abar, l))
        dl = (out[0][0] - out[1][0]).abs(); dp = (out[0][1] - out[1][1]).abs().amax(-1)
        da = (out[0][2] - out[1][2]).abs().amax(-1); dz = (out[0][3] - out[1][3]).abs().amax(-1)
        print(f"  scan={scan!s:5} {label:16s} max|d| at events <= i:  lambda {float(dl[:, :i + 1].max()):.1e}  "
              f"p {float(dp[:, :i + 1].max()):.1e}  abar {float(da[:, :i + 1].max()):.1e}  [u|Z|D] {float(dz[:, :i + 1].max()):.1e}"
              f"   | at event i+1 (must differ): lambda {float(dl[:, i + 1].max()):.2e}  p {float(dp[:, i + 1].max()):.2e}")


def loss_batch(mk, dt):
    return {"input_times": dt[:, :-1], "input_marks": mk[:, :-1], "target_time": dt[:, -1], "target_marks": mk[:, -1]}


hdr("T6  gradient routing")
for quad in (True, False):
    for mode in ("full", "self"):
        m = big(build(K, SIGNS, (2.0, 20.0, 200.0), mode=mode, seed=6, quad=quad)); m.train(); d = m.decoder
        m.set_loss_weight = 0.0
        mk, dt = stream(2, 33, seed=7)
        loss, _ = m.compute_loss(loss_batch(mk, dt), DEV); loss.backward()
        gm = [("None" if p_.grad is None else f"{float(p_.grad.abs().max()):.1e}") for p_ in d.mark.parameters()]
        print(f"  timing terms only, compensator={'quadrature' if quad else 'endpoint':10s} mode={mode:4s}: "
              f"max|grad| mark-head params {gm}   amp_raw {float(d.amp_raw.grad.abs().max()):.3e}   "
              f"rate_w {float(d.rate_w.weight.grad.abs().max()):.3e}   gate {float(d.gate.weight.grad.abs().max()):.3e}   "
              f"backbone(input_proj[1]) {float(d.input_projections[1].weight.grad.abs().max()):.3e}")
m = big(build(K, SIGNS, (2.0, 20.0, 200.0), seed=6)); m.train(); d = m.decoder
m.time_loss_weight = 0.0
loss, _ = m.compute_loss(loss_batch(*stream(2, 33, seed=7)), DEV); loss.backward()
print(f"  mark term only: max|grad| amp_raw {float(d.amp_raw.grad.abs().max()):.1e}   rate_w {float(d.rate_w.weight.grad.abs().max()):.1e}   "
      f"mark head {float(d.mark[0].weight.grad.abs().max()):.3e}   backbone {float(d.input_projections[1].weight.grad.abs().max()):.3e}")

hdr("T7  zero table")
for mode in ("full", "self"):
    m = build(K, SIGNS, (2.0, 20.0, 200.0), mode=mode, seed=8); d = m.decoder
    with torch.no_grad():
        d.amp_raw.zero_()
    mk, dt = stream(2, 40, seed=9); ts_ = dt.cumsum(1)
    r, l = d.get_states_and_event_left_states(mk, ts_)
    q = d.channel_term(l).sum() + d.channel_term(d.hidden_from_right(r[:, :-1], 0.5 * dt.unsqueeze(-1))).sum()
    q.backward()
    print(f"  A = 0, mode={mode}: q total {float(q):.1e}   max|dq/dA| {float(d.amp_raw.grad.abs().max()):.1e}")
m = build(K, SIGNS, (2.0, 20.0, 200.0), seed=8); d = m.decoder
r, l = d.get_states_and_event_left_states(mk, ts_)
d.channel_term(l).sum().backward()
sg = torch.tensor(SIGNS) != 0
print(f"  at the code's init (A = s_e alpha_r): rows with s_e = 0: {int((~sg).sum())} of {K}, max|A| there "
      f"{float(d.amplitudes()[~sg].abs().max()):.1e}, max|dq/d amp_raw| there {float(d.amp_raw.grad[~sg].abs().max()):.3e}; "
      f"signed rows {float(d.amp_raw.grad[sg].abs().max()):.3e}")

hdr("T8  sign symmetry: flip one whole row of A (one channel r, all types)")
for mode in ("full", "self"):
    m = big(build(K, SIGNS, (2.0, 20.0, 200.0), mode=mode, seed=12)); d = m.decoder
    mk, dt = stream(2, 48, seed=13); ts_ = dt.cumsum(1)
    Z0 = torch.zeros(2, 3, dtype=torch.float64)

    def rates():
        with torch.no_grad():
            r, l = d.get_states_and_event_left_states(mk, ts_)
            lam_ev = d.ground_intensity(l)
            lam_q = d.ground_intensity(d.hidden_from_right(r[:, :-1], dt.unsqueeze(-1) * torch.tensor([0.1, 0.5, 0.9], dtype=torch.float64)))
            m.eval(); loss, _ = m.compute_loss(loss_batch(mk, dt), DEV)
        return lam_ev, lam_q, float(loss), r
    a = rates()
    with torch.no_grad():
        d.amp_raw[:, 1].neg_()
    b = rates()
    print(f"  mode={mode}: max rel diff rate at events {float(((a[0] - b[0]).abs() / a[0]).max()):.1e}, between events "
          f"{float(((a[1] - b[1]).abs() / a[1]).max()):.1e}; loss {a[2]:.10f} vs {b[2]:.10f}; "
          f"Z_1 flipped sign: {bool(torch.allclose(a[3][..., -5], -b[3][..., -5]))}; max|Z_1| {float(a[3][..., -5].abs().max()):.3f}")

hdr("T9  twin state vs brute-force self term")
m = big(build(K, SIGNS, (2.0, 20.0, 200.0), mode="self", seed=14)); d = m.decoder; H, R = d.recurrent_hidden_size, d.R
mk, dt = stream(3, 60, seed=15); ts_ = dt.cumsum(1)
with torch.no_grad():
    r, l = d.get_states_and_event_left_states(mk, ts_)
    J = d._jumps(mk, l[..., :H])
    om = d.omega.double()
    worst = 0.0
    for tq_off in (0.0, 0.37, 5.0):
        tq = ts_[:, -1] + tq_off
        brute = (J ** 2 * torch.exp(-2 * om * (tq.view(-1, 1, 1) - ts_.unsqueeze(-1)))).sum(1)
        code = d.get_hidden_h(r, ts_, tq.unsqueeze(1))[:, 0, H + R:]
        worst = max(worst, float((brute - code).abs().max()))
    # also at every event, left limit
    bl = torch.stack([(J[:, :i] ** 2 * torch.exp(-2 * om * (ts_[:, i].view(-1, 1, 1) - ts_[:, :i].unsqueeze(-1)))).sum(1)
                      for i in range(60)], dim=1)
    worst_left = float((bl - l[..., H + R:]).abs().max())
    # and the twin rate reads exactly sum_r D_r
    z_self = d._pre_activation(l); d.mode = "off"; z_off = d._pre_activation(l); d.mode = "self"
    print(f"  max|D(code) - brute| after the last event (3 query times) {worst:.2e}; at 60 event left limits {worst_left:.2e}; "
          f"max D {float(l[..., H + R:].max()):.4f}")
    print(f"  max|(z_raw[self] - z_raw[off]) - sum_r D_r| = {float((z_self - z_off - l[..., H + R:].sum(-1)).abs().max()):.2e}")
    # twin jump is J^2, not A[:, e]^2
    a_e = d.amplitudes()[mk.argmax(-1)]
    typed = (mk.sum(-1, keepdim=True) > 0).double()
    incr = r[:, 1:, -R:] - l[..., H + R:]
    print(f"  twin increment: max|dD - J^2| {float((incr - J ** 2).abs().max()):.2e};  max|dD - a_e^2| {float((incr - (a_e ** 2) * typed).abs().max()):.3e} (must be > 0)")

# --------------------------------------------------------------------------- extra: evaluation compensators
hdr("EXTRA  compensator rules against a 256-node reference (random-weight test model)")
m = big(build(K, SIGNS, (2.0, 20.0, 200.0), seed=4), amp=6.0); d = m.decoder
with torch.no_grad():
    d.rate_w.weight.mul_(2.0)
    mk, dt = stream(2, 64, seed=5); ts_ = dt.cumsum(1)
    r, l = d.get_states_and_event_left_states(mk, ts_)
    ref = m.gap_compensators(r[:, :-1], dt, 256, 9.0)
    q8 = m.gap_compensators(r[:, :-1], dt, 8, 3.0)
    q32 = m.gap_compensators(r[:, :-1], dt, 32, 5.0)
    endpoint = dt * d.ground_intensity(l)
    # genuine_eval.streaming_metrics rule: trapezoid on a log grid 1e-4 .. 60 s, interpolated at the gap
    G = 32
    grid = torch.logspace(-4, math.log10(60.0), G, dtype=torch.float64)
    lam_g = d.ground_intensity(d.hidden_from_right(r[:, :-1], grid.view(1, 1, -1).expand(2, 64, -1)))   # [B, N, G]
    seg = 0.5 * (lam_g[..., 1:] + lam_g[..., :-1]) * (grid[1:] - grid[:-1])
    Lam = torch.cat([torch.zeros(2, 64, 1, dtype=torch.float64), seg.cumsum(-1)], dim=-1)
    idx = torch.searchsorted(grid, dt.contiguous()).clamp(1, G - 1)
    l_lo = Lam.gather(-1, (idx - 1).unsqueeze(-1)).squeeze(-1); l_hi = Lam.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
    frac = ((dt - grid[idx - 1]) / (grid[idx] - grid[idx - 1])).clamp(0, 1)
    ge = l_lo + frac * (l_hi - l_lo)
    ge = torch.where(dt < grid[0], lam_g[..., 0] * dt, ge)
    ok = dt > 0
    for name, v in (("gap_compensators 8 nodes (training)", q8), ("gap_compensators 32 nodes (eval-mode loss)", q32),
                    ("genuine_eval streaming rule, 32-point grid", ge), ("endpoint rule (CLI default)", endpoint)):
        rel = ((v - ref).abs() / ref.clamp_min(1e-12))[ok]
        print(f"  {name:44s} total {float((v.sum() - ref.sum()) / ref.sum()):+.3e}   per-gap median {float(rel.median()):.2e}   max {float(rel.max()):.2e}")
print("\ndone")
