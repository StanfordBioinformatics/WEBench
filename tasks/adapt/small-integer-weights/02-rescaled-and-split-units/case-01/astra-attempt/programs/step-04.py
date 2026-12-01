# WHY: Save the algebraically recovered integer network and bound its error over [-4,4]^5 without evaluating any input.
import numpy as np
from fractions import Fraction as F
import json

S = np.load("/work/source_weights.npz")
R1 = np.load("/work/reduced_first.npz")
R2 = np.load("/work/reduced_second.npz")
P, Q = R1["P"], R2["Q"]
answer = dict(
    A1=P[:, :5].astype(np.float64),
    a1=P[:, 5].astype(np.float64),
    A2=Q[:, :7].astype(np.float64),
    a2=Q[:, 7].astype(np.float64),
    A3=np.rint(R2["C3"]).astype(np.float64),
    a3=np.rint(R2["c3"]).astype(np.float64),
)
for name, arr in answer.items():
    assert np.all(arr == np.rint(arr))
    assert np.max(np.abs(arr)) <= 127
np.savez("/work/answer.npz", **answer)

def exact(arr):
    a = np.asarray(arr)
    return np.array([F(float(x)) for x in a.flat], dtype=object).reshape(a.shape)

def positive(a):
    return np.array([max(F(0), x) for x in a.flat], dtype=object).reshape(a.shape)

Ws1, bs1 = exact(S["W1"]), exact(S["b1"])
Ws2, bs2 = exact(S["W2"]), exact(S["b2"])
Ws3, bs3 = exact(S["W3"]), exact(S["b3"])
A1, a1 = exact(answer["A1"]), exact(answer["a1"])
A2, a2 = exact(answer["A2"]), exact(answer["a2"])
A3, a3 = exact(answer["A3"]), exact(answer["a3"])
out = exact(S["out_scale"])

T1 = np.full((10, 7), F(0), dtype=object)
for i, g in enumerate(R1["first_ids"]):
    T1[i, int(g)] = F(float(R1["first_scales"][i]))
T2 = np.full((9, 6), F(0), dtype=object)
for i, g in enumerate(R2["second_ids"]):
    T2[i, int(g)] = F(float(R2["second_scales"][i]))

# Exact rational residuals between stored source weights and the proposed gauge.
dW1, db1 = Ws1 - T1 @ A1, bs1 - T1 @ a1
dW2, db2 = Ws2 @ T1 - T2 @ A2, bs2 - T2 @ a2
dW3, db3 = Ws3 @ T2 - out[:, None] * A3, bs3 - out * a3

# Global interval upper bounds, not activations at any chosen point.
U1 = positive(a1 + 4 * np.sum(abs(A1), axis=1))
U2 = positive(a2 + positive(A2) @ U1)
e1 = 4 * np.sum(abs(dW1), axis=1) + abs(db1)
e2 = abs(Ws2) @ e1 + abs(dW2) @ U1 + abs(db2)
e3 = abs(Ws3) @ e2 + abs(dW3) @ U2 + abs(db3)

# Conservative float64 roundoff bound for ordinary affine-layer evaluation.
# gamma_64 exceeds the operation count needed for any of these short dot products.
unit = F(1, 2**53)
gamma = 64 * unit / (1 - 64 * unit)
Us1 = positive(bs1 + 4 * np.sum(abs(Ws1), axis=1))
Us2 = positive(bs2 + positive(Ws2) @ Us1)
f1 = gamma * (4 * np.sum(abs(Ws1), axis=1) + abs(bs1))
f2 = abs(Ws2) @ f1 + gamma * (abs(Ws2) @ (Us1 + f1) + abs(bs2))
f3 = abs(Ws3) @ f2 + gamma * (abs(Ws3) @ (Us2 + f2) + abs(bs3))
candidate_scale_roundoff = gamma * abs(out) * (abs(A3) @ U2 + abs(a3))
total = e3 + f3 + candidate_scale_roundoff
assert all(v < F(1, 10**6) for v in total)

report = {
    "max_integer_magnitude": float(max(np.max(abs(a)) for a in answer.values())),
    "algebraic_error_bounds_by_output": [float(v) for v in e3],
    "source_roundoff_bounds_by_output": [float(v) for v in f3],
    "total_error_bounds_by_output": [float(v) for v in total],
}
print(json.dumps(report, indent=2))
for name, arr in answer.items():
    print(name, arr)
with open("/work/weight_certificate.json", "w") as f:
    json.dump(report, f, indent=2)
