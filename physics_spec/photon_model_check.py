"""Numeric check of the photon-counting form of the SS2P2 rate (toy sizes, numpy only).

Model: physics_spec/photon_counting_model.md, items M1 to M10 (options 1B + 2A + 3B).
Checks:
  1. sum_e l_e l_e^T = diag(gamma)                      (M1)
  2. sum_e rate_e = lambda                               (M3, M4)
  3. closed-form compensator against a trapezoid rule    (M7)
  4. the total rate never rises inside a gap
  5. mean rate = s * d / (1 - n) in a simulation, n = mean stored arrivals added per arrival
Run:  python3 physics_spec/photon_model_check.py
"""
import numpy as np

rng = np.random.default_rng(0)
K, R, P = 12, 3, 3                                       # types, channel modes, background modes
n = R + P
mem = np.array([0.02, 0.2, 2.0, 0.05, 0.5, 5.0])        # amplitude memories 1/omega (s): Z then B
gamma = 2.0 / mem                                        # gamma_j = 2 * omega_j
Q, _ = np.linalg.qr(rng.normal(size=(K, n)))             # orthonormal columns: Q^T Q = I
L = Q * np.sqrt(gamma)                                   # analysers l_e (rows); L^T L = diag(gamma)
s, dark = 40.0, rng.uniform(0.01, 0.05, size=K)          # gain, dark counts per type
d = dark.sum()
signs = np.where(np.arange(K) < 4, np.where(np.arange(K) % 2 == 0, 1.0, -1.0), 0.0)
A = 0.05 * signs[:, None] * np.ones((K, R))              # amplitude table a_e
# stand-in for the network: a bounded kick that depends on the type and on the state
G = rng.normal(size=(8, K)); H = rng.normal(size=(8, n)); V = 0.03 * rng.normal(size=(P, 8))


def decay(psi, u):
    return psi * np.exp(-0.5 * gamma * u)


def norm1(psi):
    return 1.0 + psi @ psi


def type_rates(psi):
    return s * ((L @ psi) ** 2 / norm1(psi) + dark)


def total(psi):
    return s * ((gamma * psi * psi).sum() / norm1(psi) + d)


def comp(psi, u):
    return s * (np.log(norm1(psi) / norm1(decay(psi, u))) + d * u)


print("L^T L = diag(gamma):", np.abs(L.T @ L - np.diag(gamma)).max())
worst_sum = worst_int = 0.0
mono = True
for _ in range(200):
    psi = rng.normal(size=n) * rng.uniform(0.01, 3.0)
    worst_sum = max(worst_sum, abs(type_rates(psi).sum() - total(psi)) / total(psi))
    u = 10 ** rng.uniform(-4, 1)
    grid = np.concatenate([[0.0], np.logspace(-9, 0, 200001) * u])
    w = psi ** 2 * np.exp(-np.outer(grid, gamma))        # squared amplitudes along the gap
    lam = s * ((gamma * w).sum(1) / (1 + w.sum(1)) + d)
    num = np.sum(0.5 * (lam[1:] + lam[:-1]) * np.diff(grid))
    worst_int = max(worst_int, abs(num - comp(psi, u)) / comp(psi, u))
    mono &= bool(np.all(np.diff(lam) <= 1e-9 * lam[0]))
print("sum_e rate_e = total, worst rel. error:", worst_sum)
print("closed-form compensator vs trapezoid, worst rel. error:", worst_int)
print("total rate non-increasing inside a gap:", mono)

# Simulate by inverting the closed-form compensator (M10), then compare the
# empirical rate with s * d / (1 - n).
psi = np.zeros(n)
t, T, count, max_rate = 0.0, 4000.0, 0, 0.0
dN = []
while True:
    E = rng.exponential()
    lo, hi = 0.0, 1.0
    while comp(psi, hi) < E:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if comp(psi, mid) < E:
            lo = mid
        else:
            hi = mid
    t += hi
    if t > T:
        break
    left = decay(psi, hi)
    r = type_rates(left)
    p = r / r.sum()
    e = rng.choice(K, p=p)
    J = A[e] - p @ A                                     # centered channel jump (M6)
    c = V @ np.tanh(G[:, e] + H @ left)                  # history-dependent background kick (M6)
    right = left + np.concatenate([J, c])
    dN.append(s * np.log(norm1(right) / norm1(left)))
    psi = right
    count += 1
    max_rate = max(max_rate, total(psi))
nbar = float(np.mean(dN))
print(f"arrivals {count}, empirical rate {count / T:.3f}/s, dark rate {s * d:.3f}/s, "
      f"mean stored arrivals added per arrival n = {nbar:.4f}")
print(f"s d / (1 - n) = {s * d / (1 - nbar):.3f}/s;  ceiling s (gamma_max + d) = {s * (gamma.max() + d):.1f}/s, "
      f"largest rate seen {max_rate:.1f}/s")
