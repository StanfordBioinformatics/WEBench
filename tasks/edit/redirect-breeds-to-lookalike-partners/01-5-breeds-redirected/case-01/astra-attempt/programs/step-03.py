# WHY: Construct the stated analytic, weights-only merge and verify its algebraic properties.
import numpy as np

V = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
R = np.asarray(W["redirect"], dtype=int)
vmean, bmean = V.mean(axis=0), b.mean()
C, d = V - vmean, b - bmean
new_w, new_b = V.copy(), b.copy()
prior_bonus = 0.5 * np.log(2.0)

for s, t in R:
    pair = C[[s, t]]
    gram = pair @ pair.T
    coefficients = np.linalg.solve(gram, np.diag(gram))
    fused = coefficients @ pair
    new_w[t] = vmean + fused
    new_b[t] = bmean + coefficients @ d[[s, t]] + prior_bonus
    residual = pair @ fused - np.diag(gram)
    print(f"{s}->{t}: coefficients={coefficients}, "
          f"geometric residual={np.max(np.abs(residual)):.3g}, "
          f"new row norm={np.linalg.norm(new_w[t]):.6f}")

for s, t in R:
    new_w[s] = new_w[t]
    new_b[s] = new_b[t] - 1000.0
    assert np.array_equal(new_w[s], new_w[t])
    assert new_b[s] < new_b[t]

untouched = sorted(set(range(20)) - set(R.ravel()))
assert np.array_equal(new_w[untouched], V[untouched])
assert np.array_equal(new_b[untouched], b[untouched])
assert new_w.shape == (20, 128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))
print("Unchanged units:", untouched)
print("Saved /work/answer.npz; no network evaluations or example fitting used.")
