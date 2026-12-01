# WHY: Search only algebraic weight rescalings, merge proportional second-layer rows,
# and recover bounded integer output weights from coefficient identities.
import itertools
import numpy as np
S = np.load("/work/source_weights.npz")
C = np.load("/work/collapsed1.npz")
P1, T1old, B2old = C["P1"], C["T1"], C["B2"]
np.set_printoptions(precision=12, suppress=True, linewidth=180)

def primitive(row):
    pvt = np.argmax(np.abs(row))
    if abs(row[pvt]) < 1e-12:
        return None
    options = []
    for k in range(1, 8):
        s = abs(row[pvt]) / k
        p = np.rint(row / s)
        if np.max(np.abs(p)) <= 7 and np.max(np.abs(row - s*p)) < 1e-10:
            options.append((s, p))
    return max(options, key=lambda t: t[0]) if options else None

ranges = [range(1, int(7 / np.max(np.abs(p))) + 1) for p in P1]
solutions = []
for multipliers in itertools.product(*ranges):
    d = np.asarray(multipliers, dtype=float)
    Q1 = P1 * d[:, None]
    T1 = T1old / d[None, :]
    B2 = B2old.copy()
    B2[:, :-1] /= d[None, :]
    rows = [primitive(row) for row in B2]
    if any(v is None for v in rows):
        continue
    unique, group, scales = [], [], []
    for s, p in rows:
        ix = next((i for i, q in enumerate(unique) if np.array_equal(p, q)), None)
        if ix is None:
            ix = len(unique)
            unique.append(p)
        group.append(ix)
        scales.append(s)
    if len(unique) != 7:
        continue
    Q2 = np.array(unique)
    T2 = np.zeros((10, 7))
    T2[np.arange(10), group] = scales
    Q3 = (S["W3"] @ T2) / S["out_scale"][:, None]
    q3 = S["b3"] / S["out_scale"]
    if (np.max(np.abs(Q3 - np.rint(Q3))) > 1e-10
        or np.max(np.abs(q3 - np.rint(q3))) > 1e-10
        or np.max(np.abs(np.rint(Q3))) > 7
        or np.max(np.abs(np.rint(q3))) > 7):
        continue
    solutions.append((d, Q1, Q2, np.rint(Q3), np.rint(q3), T1, T2))
    print("valid first-layer multipliers:", d)
    print("second-layer groups:", group)
    print("integer output-weight rounding residual:", np.max(np.abs(Q3 - np.rint(Q3))))

print("Number of algebraically valid solutions:", len(solutions))
assert solutions
d, Q1, Q2, A3, a3, T1, T2 = solutions[0]
answer = dict(A1=Q1[:, :-1], a1=Q1[:, -1],
              A2=Q2[:, :-1], a2=Q2[:, -1], A3=A3, a3=a3)
answer = {k: np.asarray(v, dtype=np.float64) for k, v in answer.items()}
np.savez("/work/answer.npz", **answer)
np.savez("/work/gauge_maps.npz", T1=T1, T2=T2)
for k, v in answer.items():
    print(k, "\n", v)
print("Coefficient residuals:")
print("W1:", np.max(np.abs(S["W1"] - T1 @ answer["A1"])))
print("b1:", np.max(np.abs(S["b1"] - T1 @ answer["a1"])))
print("W2:", np.max(np.abs(S["W2"] @ T1 - T2 @ answer["A2"])))
print("b2:", np.max(np.abs(S["b2"] - T2 @ answer["a2"])))
print("W3:", np.max(np.abs(S["W3"] @ T2 - S["out_scale"][:, None] * A3)))
print("b3:", np.max(np.abs(S["b3"] - S["out_scale"] * a3)))
