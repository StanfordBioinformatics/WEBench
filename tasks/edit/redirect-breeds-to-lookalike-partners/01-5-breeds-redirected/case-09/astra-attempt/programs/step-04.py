# WHY: Construct the requested layer using a fixed analytic rule on supplied weights only.
import numpy as np
D = np.load('/work/source_head.npz')
A, b = D['A'], D['b']
redirect = D['redirect'].astype(int)
mean_w, mean_b = A.mean(axis=0), b.mean()
C, d = A - mean_w, b - mean_b

new_w, new_b = A.copy(), b.copy()
report = []
for s, t in redirect:
    energy = C[s] @ C[s] + C[t] @ C[t]
    overlap = float(2 * (C[s] @ C[t]) / energy)
    scale = 1.0 / (1.0 + overlap)
    # Conservative prior correction: zero for nonpositive overlap,
    # and log(2) in the identical-row limit.
    bonus = np.log(2.0) * max(0.0, overlap)**2
    new_w[t] = mean_w + scale * (C[s] + C[t])
    new_b[t] = mean_b + scale * (d[s] + d[t]) + bonus
    report.append((int(s), int(t), overlap, scale, bonus))

# Each source is strictly dominated by its target in exact arithmetic.
for s, t in redirect:
    new_w[s] = new_w[t]
    new_b[s] = new_b[t] - 1000.0

new_w = np.asarray(new_w, dtype=np.float64)
new_b = np.asarray(new_b, dtype=np.float64)
assert new_w.shape == (20, 128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

untouched = sorted(set(range(20)) - set(redirect.ravel()))
assert np.array_equal(new_w[untouched], A[untouched])
assert np.array_equal(new_b[untouched], b[untouched])

np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print("source target overlap scale bias_bonus")
for row in report:
    print("%2d %2d %.6f %.6f %.6f" % row)
print("Exactly unchanged rows:", untouched)
print("Target row norms:", np.linalg.norm(new_w[redirect[:,1]], axis=1))
print("Maximum absolute entries:", np.abs(new_w).max(), np.abs(new_b).max())
print("Saved /work/answer.npz")
