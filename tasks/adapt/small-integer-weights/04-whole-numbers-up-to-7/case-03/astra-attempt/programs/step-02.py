# WHY: Recover an integer network by positive rescaling and duplicate-unit merging, using weights only.
import numpy as np
from fractions import Fraction
from math import lcm, gcd
from functools import reduce

S = np.load("/work/source_weights.npz")
bound = int(S["weight_bound"][0])

def primitive_ray(v):
    v = np.asarray(v, dtype=np.float64)
    ref = np.max(np.abs(v))
    ratios = np.where(np.abs(v) < 1e-12*ref, 0., v/ref)
    fs = [Fraction(float(z)).limit_denominator(10000) for z in ratios]
    den = lcm(*(f.denominator for f in fs))
    ints = [f.numerator*(den//f.denominator) for f in fs]
    g = reduce(gcd, (abs(n) for n in ints if n))
    q = np.array([n//g for n in ints], dtype=np.int64)
    scale = float(np.dot(v, q)/np.dot(q, q))
    assert scale > 0
    err = np.max(np.abs(v-scale*q))
    assert err < 1e-10*max(1., ref), (v, q, scale, err)
    return q, scale

def merge_rays(M):
    rays, mapping, scales = [], [], []
    for row in M:
        q, scale = primitive_ray(row)
        matches = [j for j, r in enumerate(rays) if np.array_equal(q, r)]
        if matches:
            j = matches[0]
        else:
            j = len(rays)
            rays.append(q)
        mapping.append(j)
        scales.append(scale)
    T = np.zeros((len(M), len(rays)))
    T[np.arange(len(M)), mapping] = scales
    return np.array(rays), T, np.array(mapping)

B1 = np.column_stack((S["W1"], S["b1"]))
Q1, T1primitive, map1 = merge_rays(B1)
assert Q1.shape == (8, 8)
print("First-layer primitive affine rows:\n", Q1)
print("First-layer source-to-merged mapping:", map1)

# Doubling these primitive rows keeps their entries <=7 and enables bounded
# integer coefficients in the second layer.
k1 = np.array([2, 2, 1, 2, 1, 1, 1, 2], dtype=np.int64)
B1int = Q1*k1[:, None]
T1 = T1primitive/k1[None, :]
assert np.max(np.abs(B1int)) <= bound

B2folded = np.column_stack((S["W2"] @ T1, S["b2"]))
Q2, T2primitive, map2 = merge_rays(B2folded)
assert Q2.shape == (5, 9)
print("Second-layer primitive affine rows:\n", Q2)
print("Second-layer source-to-merged mapping:", map2)

C3 = (S["W3"] @ T2primitive)/S["out_scale"][:, None]
print("Output coefficients before final integer gauge:\n", C3)
k2 = []
for j, row in enumerate(Q2):
    choices = []
    for k in range(1, bound//int(np.max(np.abs(row))) + 1):
        col = C3[:, j]/k
        if np.max(np.abs(col-np.rint(col))) < 1e-9 and np.max(np.abs(np.rint(col))) <= bound:
            choices.append(k)
    assert choices, (j, row, C3[:, j])
    k2.append(choices[0])
k2 = np.array(k2, dtype=np.int64)
B2int = Q2*k2[:, None]
T2 = T2primitive/k2[None, :]
A3 = np.rint(C3/k2[None, :])
a3raw = S["b3"]/S["out_scale"]
assert np.max(np.abs(a3raw-np.rint(a3raw))) < 1e-10

answer = {
    "A1": B1int[:, :7].astype(np.float64),
    "a1": B1int[:, 7].astype(np.float64),
    "A2": B2int[:, :8].astype(np.float64),
    "a2": B2int[:, 8].astype(np.float64),
    "A3": A3.astype(np.float64),
    "a3": np.rint(a3raw).astype(np.float64),
}
for name, a in answer.items():
    assert np.all(a == np.rint(a)) and np.max(np.abs(a)) <= bound
    print(name, "\n", a)
np.savez("/work/answer.npz", **answer)
np.savez("/work/gauge_maps.npz", T1=T1, T2=T2, k1=k1, k2=k2)

print("Integer gauges:", k1, k2)
print("Weight identity residuals:")
print("layer 1:", np.max(np.abs(B1 - T1 @ B1int)))
print("layer 2:", np.max(np.abs(B2folded - T2 @ B2int)))
print("layer 3:", np.max(np.abs(S["W3"] @ T2 - S["out_scale"][:, None]*A3)))
print("output bias:", np.max(np.abs(S["b3"] - S["out_scale"]*answer["a3"])))
