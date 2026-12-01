# WHY: Construct the target from exact ReLU/absolute-value identities and box bounds.
# No network is evaluated on any input in this block.
import numpy as np
from pathlib import Path

D = np.load("/work/source_arrays.npz")
W1, d1 = D["src_W1"], D["src_b1"]
W2, d2 = D["src_W2"], D["src_b2"]
Vs, cs = D["src_V"], D["src_c"]
lo, hi = D["box_lo"], D["box_hi"]

def affine_bounds(M, b, lower, upper):
    pos, neg = np.maximum(M, 0), np.minimum(M, 0)
    return pos @ lower + neg @ upper + b, pos @ upper + neg @ lower + b

p1lo, p1hi = affine_bounds(W1, d1, lo, hi)
assert p1lo[1] >= 0
assert np.all(D["layer_tied"] == 0)
reps = [0, 2, 3, 5]
pairs = [(0,0,1), (4,0,-1), (2,1,1), (8,1,-4),
         (3,2,1), (7,2,-1), (5,3,1), (6,3,-2)]

T = {}
T["A1"] = np.zeros((20,5))
T["A1"][:5] = np.eye(5)
T["b1"] = np.zeros(20)
T["b1"][10:] = 1.0
# Product layer outputs (x,0,...,0).

T["A2"] = np.zeros((12,10))
T["b2"] = np.zeros(12)
T["A2"][:4,:5] = W1[reps]
T["b2"][:4] = d1[reps]
T["A2"][4:9,:5] = np.eye(5)
T["b2"][4:9] = -lo
# g2 contains four absolute affine forms followed by x-lo.

H = np.zeros((9,12))
h = np.zeros(9)
for i, r, alpha in pairs:
    q = reps[r]
    assert np.array_equal(W1[i], alpha * W1[q])
    assert d1[i] == alpha * d1[q]
    H[i,r] = abs(alpha)/2
    H[i,4:9] = (alpha/2)*W1[q]
    h[i] = (alpha/2)*(d1[q] + W1[q] @ lo)
H[1,4:9] = W1[1]
h[1] = d1[1] + W1[1] @ lo
# Exact identity throughout the box: h_source_1 = H g2 + h.

B = W2 @ H
beta = W2 @ h + d2
h1lo, h1hi = np.maximum(p1lo,0), np.maximum(p1hi,0)
p2lo, p2hi = affine_bounds(W2, d2, h1lo, h1hi)
carrylo, carryhi = affine_bounds(Vs/2, np.zeros(3), p2lo, p2hi)
offset = np.maximum(0, np.ceil(1 - carrylo))

T["A3"] = np.zeros((14,12))
T["b3"] = np.zeros(14)
T["A3"][:10] = B
T["b3"][:10] = beta
T["A3"][10:13] = (Vs/2) @ B
T["b3"][10:13] = (Vs/2) @ beta + offset
assert np.all(carrylo + offset >= 1)
# First 10 channels: |p2|. Next 3: (Vs/2)p2 + offset, nonnegative.

scale = np.float64(2.0**-48)
T["A4"] = np.zeros((6,14))
T["b4"] = np.zeros(6)
T["A4"][:3,:10] = scale*(Vs/2)
T["A4"][:3,10:13] = scale*np.eye(3)
T["b4"][:3] = scale*(cs-offset)
# Before sine, the first three channels equal scale * source_output.

for k in range(5,9):
    T[f"A{k}"] = np.eye(6)
    T[f"b{k}"] = np.zeros(6)
T["V"] = np.zeros((3,6))
T["V"][:,:3] = np.eye(3)/scale
T["c"] = np.zeros(3)

expected = {f"A{k}" for k in range(1,9)} | {f"b{k}" for k in range(1,9)} | {"V","c"}
assert set(T) == expected
for name, value in T.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e15
np.savez("/work/answer.npz", **T)

ylo, yhi = affine_bounds(Vs, cs, np.maximum(p2lo,0), np.maximum(p2hi,0))
M = np.maximum(np.abs(ylo),np.abs(yhi))
# Four identity-matrix softsign layers compose as s/(1+4|s|).
tail_error = scale**2*M**3/6 + 4*scale*M**2
print("Always-active first-layer unit interval:", (p1lo[1], p1hi[1]))
print("Opposite-pair coefficient identities: verified exactly")
print("Carry offsets:", offset)
print("Carry lower bounds after shifting:", carrylo+offset)
print("Source output interval bounds:", ylo, yhi)
print("Uniform exact-arithmetic absolute tail-error bounds:", tail_error)
print("Largest submitted entry:", max(np.max(np.abs(a)) for a in T.values()))
print("Saved /work/answer.npz")
np.savez("/work/design_certificate.npz", H=H, h=h, B=B, beta=beta,
         offset=offset, ylo=ylo, yhi=yhi, tail_error=tail_error)

# Prepare inputs for EXECUTE only; do not evaluate a network here.
import itertools
from scipy.optimize import linprog
corners = np.array(list(itertools.product(*zip(lo,hi))), dtype=np.float64)
for k in range(4):
    np.save(f"/work/test_{k}.npy", corners[8*k:8*k+8])
boundary = []
for q in reps:
    r = linprog(np.zeros(5), A_eq=W1[q:q+1], b_eq=-d1[q:q+1],
                bounds=list(zip(lo,hi)), method="highs")
    assert r.success
    witness = np.clip(r.x,lo,hi)
    boundary.extend([witness, (1-2.0**-30)*witness + 2.0**-30*(lo+hi)/2])
np.save("/work/test_4.npy", np.array(boundary))
rng = np.random.default_rng(202605)
interior = lo + rng.uniform(size=(8,5))*(hi-lo)
interior[0] = (lo+hi)/2
np.save("/work/test_5.npy", interior)
print("Prepared 32 corners, 8 LP-boundary/near-boundary points, and 8 interior points for EXECUTE.")
