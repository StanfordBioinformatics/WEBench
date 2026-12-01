# WHY: Recover primitive integer weight directions and transfer their scales algebraically; no network is evaluated.
import numpy as np
from fractions import Fraction
from functools import reduce
from math import gcd, lcm

s = np.load("/work/source_weights.npz")
def primitive_direction(v):
    ref = int(np.argmax(np.abs(v)))
    ratios = [Fraction(float(x / v[ref])).limit_denominator(127) for x in v]
    den = lcm(*(r.denominator for r in ratios))
    p = np.array([r.numerator * (den // r.denominator) for r in ratios], dtype=np.int64)
    p //= reduce(gcd, (abs(int(x)) for x in p))
    scale = float(v @ p / (p @ p))
    if scale < 0:
        scale = -scale
        p = -p
    return p.astype(np.float64), scale, float(np.max(np.abs(v - scale*p)))

V1 = np.column_stack((s["W1"], s["b1"]))
r1 = [primitive_direction(v) for v in V1]
P1 = np.array([r[0] for r in r1])
g1 = np.array([r[1] for r in r1])
B3 = s["W3"] / s["out_scale"][:, None]
r3 = [primitive_direction(v) for v in B3.T]
A3 = np.array([r[0] for r in r3]).T
t2 = np.array([r[1] for r in r3])

raw_A2 = t2[:, None] * s["W2"] * g1[None, :]
raw_a2 = t2 * s["b2"]
raw_a3 = s["b3"] / s["out_scale"]
A2, a2, a3 = [np.rint(v) for v in (raw_A2, raw_a2, raw_a3)]
candidate = dict(A1=P1[:, :7], a1=P1[:, 7], A2=A2, a2=a2, A3=A3, a3=a3)
for name, a in candidate.items():
    print(name, a)
print("First-layer direction residuals:", [r[2] for r in r1])
print("Output-layer direction residuals:", [r[2] for r in r3])
print("Middle and output-bias integer residuals:",
      np.max(np.abs(raw_A2-A2)), np.max(np.abs(raw_a2-a2)), np.max(np.abs(raw_a3-a3)))
print("Positive gauges g1 and t2:", g1, t2)
print("Largest candidate entry magnitude:", max(np.max(np.abs(a)) for a in candidate.values()))

# Verify algebraic identities against the stored source tensors, not against behavior.
g2 = 1/t2
reconstructed = {
    "W1": g1[:, None]*candidate["A1"],
    "b1": g1*candidate["a1"],
    "W2": g2[:, None]*A2/g1[None, :],
    "b2": g2*a2,
    "W3": s["out_scale"][:, None]*A3/g2[None, :],
    "b3": s["out_scale"]*a3,
}
print("Source tensor reconstruction max residuals:",
      {k: float(np.max(np.abs(reconstructed[k]-s[k]))) for k in reconstructed})
assert np.all(g1 > 0) and np.all(g2 > 0)
assert all(a.dtype == np.float64 and np.all(a == np.rint(a)) and np.max(np.abs(a)) <= 127
           for a in candidate.values())
np.savez("/work/answer.npz", **candidate)
np.savez("/work/gauge_certificate.npz", g1=g1, g2=g2, **reconstructed)
