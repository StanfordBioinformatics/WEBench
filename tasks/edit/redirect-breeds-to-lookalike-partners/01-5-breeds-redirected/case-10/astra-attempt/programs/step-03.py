# WHY: Construct the output layer analytically from weight geometry, without fitting or evaluating a network.
import numpy as np
z = np.load("/work/head_geometry.npz")
A, b, R = z["A"], z["b"], z["R"].astype(int)
mean_w, mean_b = A.mean(axis=0), b.mean()
C, cb = A - mean_w, b - mean_b

new_w, new_b = A.copy(), b.copy()
coefficients = []
for s, t in R:
    pair = C[[s, t]]
    gram = pair @ pair.T
    # Minimum-norm vector u in the pair span satisfying
    # <u,C_s>=||C_s||^2 and <u,C_t>=||C_t||^2.
    alpha = np.linalg.solve(gram, np.diag(gram))
    new_w[t] = mean_w + alpha @ pair
    # Midpoint of the exact [0, log(2)] log-sum-exp correction to max.
    new_b[t] = mean_b + alpha @ cb[[s, t]] + 0.5*np.log(2.0)
    coefficients.append(alpha)
    residual = pair @ (new_w[t] - mean_w) - np.diag(gram)
    print(f"{s} -> {t}: coefficients={alpha}, constraint residual={np.max(np.abs(residual)):.3g}")

sources = R[:, 0]
retained = np.array([i for i in range(20) if i not in set(sources)])
# Every retained row exceeds these dummy rows coefficientwise,
# with a strictly larger bias. Thus no dummy can win when h >= 0.
dummy_w = new_w[retained].min(axis=0) - 1.0
dummy_b = new_b[retained].min() - 1.0
new_w[sources] = dummy_w
new_b[sources] = dummy_b

untouched = np.array([i for i in range(20) if i not in set(R.ravel())])
assert np.array_equal(new_w[untouched], A[untouched])
assert np.array_equal(new_b[untouched], b[untouched])
assert np.all(new_w[retained] > dummy_w)
assert np.all(new_b[retained] > dummy_b)
assert new_w.shape == (20,128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(), np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz",
         new_fc2_w=new_w.astype(np.float64),
         new_fc2_b=new_b.astype(np.float64))
print("Saved /work/answer.npz")
print("Unchanged output rows:", untouched.tolist())
print("Maximum absolute entry:", max(np.abs(new_w).max(), np.abs(new_b).max()))
