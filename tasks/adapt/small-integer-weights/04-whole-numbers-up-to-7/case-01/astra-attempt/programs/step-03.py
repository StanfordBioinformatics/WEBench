# WHY: Recover integer gauges and merge positive-proportional units using weight tensors only.
import numpy as np
from itertools import product
from math import gcd
from functools import reduce

S = np.load("/work/source_weights.npz")
B = int(S["weight_bound"][0])

def primitive_row(v):
    v = np.asarray(v)
    peak = np.max(np.abs(v))
    if peak == 0:
        return np.zeros(v.shape, dtype=int), 1.0, 0.0
    for n in range(1, B + 1):
        p = np.rint(v * (n / peak)).astype(int)
        scale = np.dot(v, p) / np.dot(p, p)
        err = np.max(np.abs(v - scale * p))
        if scale > 0 and err < 1e-10 * max(1.0, peak):
            divisor = reduce(gcd, np.abs(p).tolist())
            p //= divisor
            scale *= divisor
            return p, scale, err
    return None

C1 = np.column_stack([S["W1"], S["b1"]])
rows1, group1, scales1 = [], [], []
for row in C1:
    fit = primitive_row(row)
    assert fit is not None
    p, s, e = fit
    key = tuple(p)
    if key not in rows1:
        rows1.append(key)
    group1.append(rows1.index(key))
    scales1.append(s)
P1 = np.array(rows1, dtype=int)
scales1 = np.array(scales1)
assert len(P1) == 7

V2 = np.zeros((8, 7))
for i, g in enumerate(group1):
    V2[:, g] += S["W2"][:, i] * scales1[i]

print("Primitive first-layer affine rows:\n", P1)
print("First-layer groups:", group1)
print("First-layer positive scales:", scales1)
print("First-layer max coefficient residual:",
      np.max(np.abs(C1 - scales1[:, None] * P1[group1])))
print("Merged second-layer affine matrix:")
print(np.column_stack([V2, S["b2"]]))

a3 = np.rint(S["b3"] / S["out_scale"])
assert np.max(np.abs(S["b3"] / S["out_scale"] - a3)) < 1e-10
ranges1 = [range(1, B // np.max(np.abs(row)) + 1) for row in P1]
solutions = []
for ks in product(*ranges1):
    k = np.array(ks)
    C2 = np.column_stack([V2 / k[None, :], S["b2"]])
    rows2, group2, scales2 = [], [], []
    for row in C2:
        fit = primitive_row(row)
        if fit is None:
            break
        p, s, e = fit
        key = tuple(p)
        if key not in rows2:
            rows2.append(key)
        group2.append(rows2.index(key))
        scales2.append(s)
    else:
        if len(rows2) != 6:
            continue
        P2 = np.array(rows2, dtype=int)
        scales2 = np.array(scales2)
        V3 = np.zeros((3, 6))
        for j, g in enumerate(group2):
            V3[:, g] += S["W3"][:, j] / S["out_scale"] * scales2[j]
        qs = []
        for g in range(6):
            good = []
            for q in range(1, B // np.max(np.abs(P2[g])) + 1):
                col = V3[:, g] / q
                if (np.max(np.abs(col - np.rint(col))) < 1e-9
                        and np.max(np.abs(np.rint(col))) <= B):
                    good.append(q)
            if not good:
                break
            qs.append(good)
        else:
            for qtuple in product(*qs):
                q = np.array(qtuple)
                F1 = k[:, None] * P1
                F2 = q[:, None] * P2
                A3 = np.rint(V3 / q[None, :])
                tensors = dict(A1=F1[:, :5].astype(float),
                               a1=F1[:, 5].astype(float),
                               A2=F2[:, :7].astype(float),
                               a2=F2[:, 7].astype(float),
                               A3=A3.astype(float), a3=a3.astype(float))
                solutions.append((tensors, k, q, group2, scales2, P2, V3))
print("Number of bounded integer solutions:", len(solutions))
assert solutions
tensors, k, q, group2, scales2, P2, V3 = solutions[0]
np.savez("/work/answer.npz", **tensors)
np.savez("/work/gauge_certificate.npz",
         P1=P1, group1=group1, scales1=scales1, k=k,
         P2=P2, group2=group2, scales2=scales2, q=q)
print("Chosen first-layer multipliers:", k)
print("Second-layer groups:", group2)
print("Chosen second-layer multipliers:", q)
for name, value in tensors.items():
    print(name, "\n", value)
print("Second-layer max coefficient residual:",
      np.max(np.abs(np.column_stack([V2 / k, S["b2"]])
                    - scales2[:, None] * P2[group2])))
print("Output-layer max coefficient residual:",
      np.max(np.abs(V3 - tensors["A3"] * q)))
print("Output-bias residual:",
      np.max(np.abs(S["b3"] - S["out_scale"] * a3)))
