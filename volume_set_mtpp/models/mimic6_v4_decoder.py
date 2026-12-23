"""mimic6_v4 -- mimic6 with the rules of the whole system, the kick included, and a learned
number of emitters.

The user's arrangement of 2026-12-17 ("I want mimic6 to satisfy the last two
for s emitters and give click to the detect who is hit and have hidden
emitter.  Also.  I want mimic6 to overcome the first three limits ... call it
mimic6_v4"; then, the same day: "I wish the number of emitters to be learned
for mimic6_v4.  Please make sure that s is not fixed").  The "last two" are
the click of ONE emitter and the hidden emitter; the "three limits" are those
of mimic6_exact: its kick is no physical operation, its score follows one drawn
path, and its rules hold for one arrangement of emitters and detectors.

    system     s emitters of mimic6 (a ground level and K colours x M memories each); behind
               the prism one detector per colour collects the light of every emitter, each
               emitter's light in a mode of its own with its reference beta_c, so a click
               names the colour and not the emitter.  The record is (time, type)
    learned    the gain s > 0 (the number of emitters, a real number: the parameter log_gain
               of mimic6, with its start); reference amplitudes beta_c; tables a, c; the kick
               layer; the backbone

    V0  count       N = round(s) stored emitters (at least 1, at most max_emitters), each with
                    the weight w = s / N.  N follows s before every training window and when
                    the module changes between training and evaluation (recount), so
                    |w - 1| <= 1 / (2 N) unless N is at its cap
    V1  rates       rate_c = w sum_i r_c(i),  r_c(i) = [ (A_c(i) + beta_c g_i)^2 + beta_c^2 E_i ] / (g_i^2 + E_i)
    V2  quiet gap   every emitter follows C4 of mimic6
    V3  compensator w sum_i [ B u - log( n_i(u) / n_i(0) ) ],  n_i = g_i^2 + E_i
    V4  arrival e   ONE emitter j clicked: (g_j, psi_j) <- (A_e(j) + beta_e g_j, beta_e psi_j); it is
                    emitter i with probability r_e(i) / sum_i r_e(i) (the hidden emitter)
    V5  feedback    a drive pulse on EVERY emitter: the rotation by theta = arctan |k|_S in the
                    plane of the ground level and the direction k,
                        a_i = sum_c k_c^T S psi_i,c            (the emitter's amplitude along k)
                        g_i   <- rho (g_i - a_i)
                        psi_i <- psi_i + k (rho g_i - sigma a_i)
                        rho = 1 / sqrt(1 + |k|_S^2),  sigma = rho^2 / (1 + rho),  |k|_S^2 = sum_c k_c^T S k_c
                    with k the centred kick of C7 (p = the pooled marks at the left limit)

The learned number of emitters.  A number of emitters is the size of a tensor,
so it cannot move by a gradient.  The gain s is a real parameter; N = round(s)
emitters are stored and each stands for w = s / N emitters: its rates and its
compensator are multiplied by w, and a click still changes ONE stored emitter.
For every w > 0 these rules define a point process (the joint density of a
record and a path of clicked emitters is prod_n w r_e(j_n) exp(-w sum_i int
r(i))).  With w = 1 they are X1-X4 of mimic6_exact, the textbook rules of N
independent emitters; with N = 1 they are the rules of mimic6 at gain s.  The
gradient of the score in log s is the compensator minus the arrivals counted
(the weight multiplies every rate and N is held fixed inside a window); the
count then follows the gain, and the other effects of the number of emitters
(the share 1 / N of the pool that one click changes, how far one emitter is
excited) enter through the count.  States carried with another count are
resized (a random subset, or all and random copies).  The departure from the
rules of a whole number of emitters is the weight, at most 1 / (2 N) from 1.
A rollout at kappa has the gain kappa s: round(kappa N) stored emitters with the
weight kappa s / round(kappa N).

V5 replaces X5 of mimic6_exact (psi_i + g_i k, then a scaling to unit norm).
That map is linear but not norm-preserving, so no controller can apply it to
an emitter with certainty; the pulse is the unitary exp(theta (|k><0| - |0><k|)
/ |k|) of a resonant drive, which a controller can apply.  The two are the
same map for an emitter in its ground state at every size of k (both give (1,
k) / sqrt(1 + |k|^2)).  For an excited emitter they differ already in first
order in k: the pulse also moves amplitude from the direction k back to the
ground level (the term - a_i), which the added kick leaves out, and the
unit-norm states differ by a_i (-E_i, g_i psi_i), of size |a_i| sqrt(E_i) <=
|k|_S E_i (corrected 2026-12-17; an earlier version of this text said they
agree to first order for every state).  With V5 every rule of the model is
one of continuous measurement with feedback: the no-click evolution and the
click operators of the emitters, and a unitary between them.

The score.  The record does not name the emitter that clicked, and the
likelihood of the pooled record is a sum over N^n paths of clicked emitters
that has no closed form.  Training follows one drawn path (mimic6_exact).  The
streaming evaluator follows `paths` paths side by side (a particle filter:
weights from the rate of the observed type and the survival of the gap,
resampled at every chunk), so every reported quantity is that of the mixture
over paths and tends to the exact one as `paths` grows; it reports the spread
of the paths.

The arrangement.  The rules are exact when the light of different emitters
does not overlap in mode.  One detector per colour that collects every
emitter's mode is then the same measurement as one detector per emitter and
colour whose clicks are pooled.  Light of different emitters in ONE mode
entangles them at every click; that state has 613^s amplitudes and is not
computed here.
"""
from __future__ import annotations

import math

from .mimic6_exact_decoder import DEFAULT_MEMORIES, Mimic6ExactDecoder

__all__ = ["Mimic6V4Decoder", "DEFAULT_MEMORIES"]


class Mimic6V4Decoder(Mimic6ExactDecoder):
    is_mimic6_v4 = True
    model_tag = "mimic6_v4"
    pulse = True                      # V5: the kick is a drive pulse (a rotation)
    learn_gain = True                 # V0: the gain s is learned; round(s) stored emitters of weight s / round(s)

    def __init__(self, *args, paths: int = 8, gain_cap: float = 4.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_paths = max(1, int(paths))      # paths of clicked emitters the streaming evaluator follows
        start = self.emitters
        # the count may grow to gain_cap times its start (memory and time grow with it); beyond
        # that the gain keeps moving and the weight of a stored emitter exceeds 1
        self.max_emitters = max(start, int(math.ceil(float(gain_cap) * start)))
        self.init_scales = dict(self.init_scales, eval_paths=self.eval_paths, kick_rule="drive pulse",
                                gain_learned=True, emitters_start=start, max_emitters=self.max_emitters)
