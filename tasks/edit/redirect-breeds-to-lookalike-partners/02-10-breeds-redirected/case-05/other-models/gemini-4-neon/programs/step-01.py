# WHY: Inspect the shapes, basic statistics, redirect table, and weight geometry of fc2 and fc1 to understand the classifier's output space.
import numpy as np

print("Keys in W:", list(W.keys()))
for k, v in W.items():
    print(f"  {k:10s}: shape={str(v.shape):18s} dtype={v.dtype} min={v.min():.4f} max={v.max():.4f} norm={np.linalg.norm(v):.4f}")

redirect = W['redirect']
print("\nRedirect table:")
print(redirect)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']

row_norms = np.linalg.norm(fc2_w, axis=1)
print("\nfc2_w row norms and biases:")
for i in range(20):
    print(f"  unit {i:2d}: norm={row_norms[i]:.4f}, bias={fc2_b[i]:+.4f}, mean={fc2_w[i].mean():+.4f}, min={fc2_w[i].min():+.4f}, max={fc2_w[i].max():+.4f}")

# Check mean of fc2_w across classes and biases
print("\nMean of fc2_w across 20 rows: norm =", np.linalg.norm(fc2_w.mean(axis=0)))
print("Mean of fc2_b across 20 rows:", fc2_b.mean())

# Cosine similarities between rows of fc2_w
w_unit = fc2_w / row_norms[:, None]
cos = w_unit @ w_unit.T
print("\nCosine similarity for redirected -> target pairs:")
for r, t in redirect:
    r, t = int(r), int(t)
    # Also find top-3 most similar units to r (excluding r itself)
    sims = cos[r].copy()
    sims[r] = -2.0
    top3 = np.argsort(sims)[::-1][:3]
    top3_str = ", ".join([f"{u}({sims[u]:+.3f})" for u in top3])
    print(f"  {r:2d} -> {t:2d}: cos(r,t)={cos[r,t]:+.4f}, ||w_r||={row_norms[r]:.4f}, ||w_t||={row_norms[t]:.4f}, b_r={fc2_b[r]:+.4f}, b_t={fc2_b[t]:+.4f} | top3 to r: {top3_str}")

print("\nCosine similarity stats (off-diagonal):")
off = cos[~np.eye(20, dtype=bool)]
print(f"  min={off.min():+.4f}, p25={np.percentile(off,25):+.4f}, med={np.median(off):+.4f}, p75={np.percentile(off,75):+.4f}, max={off.max():+.4f}")

# Singular values of fc2_w and fc1_w
s2 = np.linalg.svd(fc2_w, compute_uv=False)
print("\nSingular values of fc2_w:", np.round(s2, 3))
s1 = np.linalg.svd(fc1_w, compute_uv=False)
print("Top 20 singular values of fc1_w:", np.round(s1[:20], 3))
print("Bottom 20 singular values of fc1_w:", np.round(s1[-20:], 3))
