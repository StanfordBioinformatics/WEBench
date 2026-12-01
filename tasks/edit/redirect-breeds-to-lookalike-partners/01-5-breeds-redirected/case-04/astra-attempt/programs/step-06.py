# WHY: Write the analytic pair-merge layer, using Pass 1 only for the stated shared-direction projection.
import numpy as np

z = np.load("/work/source_head.npz")
A, b, R, F, d = (z[k] for k in ["A","b","R","F","d"])
with np.load("/work/pass_1.npz") as p:
    print("Pass 1 fields:", p.files)
    H = np.asarray(p["source__fc1"], dtype=np.float64)

mu = H.mean(axis=0)
mu_norm = np.linalg.norm(mu)
assert np.isfinite(mu_norm) and mu_norm > 0
u = mu / mu_norm

common = A.mean(axis=0)
C = A - common
# Remove the measured direction from the scale correction, not from the fixed network.
C_perp = C - np.outer(C @ u, u)

G_head = C_perp @ C_perp.T
F_aug = np.column_stack([F, d])
B = C_perp @ F_aug
G_upstream = B @ B.T
trace_scale = np.trace(G_head) / np.trace(G_upstream)
G = .75*G_head + .25*trace_scale*G_upstream

new_w = A.copy()
new_b = b.copy()
coefficients = []
for s, t in R:
    alpha = (G[s,s] + G[t,t]) / (G[s,s] + G[t,t] + 2*G[s,t])
    new_w[t] = common + .5*(C[s]+C[t]) + (alpha-.5)*(C_perp[s]+C_perp[t])
    new_b[t] = .5*(b[s]+b[t]) + np.log(2.0)
    coefficients.append(alpha)

# A source can never beat its target: same weight row, strictly lower bias.
for s, t in R:
    new_w[s] = new_w[t]
    new_b[s] = new_b[t] - 1000.0

new_w = np.asarray(new_w, dtype=np.float64)
new_b = np.asarray(new_b, dtype=np.float64)
assert new_w.shape == (20,128) and new_b.shape == (20,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert np.max(np.abs(new_w)) <= 1e6 and np.max(np.abs(new_b)) <= 1e6
untouched = sorted(set(range(20)) - set(R.ravel()))
assert np.array_equal(new_w[untouched], A[untouched])
assert np.array_equal(new_b[untouched], b[untouched])

np.savez("/work/answer.npz", new_fc2_w=new_w, new_fc2_b=new_b)
np.savez("/work/design_record.npz", background_direction=u,
         merge_coefficients=np.asarray(coefficients),
         metric_upstream_trace_scale=np.asarray(trace_scale))
print("Measured mean-direction norm:", mu_norm)
print("Merge coefficients:", np.asarray(coefficients))
print("Unchanged rows:", untouched)
print("Largest absolute submitted weight / bias:",
      np.max(np.abs(new_w)), np.max(np.abs(new_b)))
print("Saved /work/answer.npz")
