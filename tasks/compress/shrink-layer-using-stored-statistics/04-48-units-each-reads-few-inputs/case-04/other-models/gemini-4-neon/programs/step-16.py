# WHY: Inspect per-sample Mahalanobis distances of verify_x.npy and output/hidden norms from Pass 1 to diagnose why sample 4 had error 0.833.
import numpy as np

X = np.load("/work/verify_x.npy")
p1 = np.load("/work/pass_1.npz")
law = np.load("/work/law_params.npz")
mu, Sigma, mu_h, Ch = law["mu"], law["Sigma"], law["mu_h"], law["Ch"]
g2, be2 = W["g2"], W["be2"]

y_src = p1["source__outputs"]
y_ans = p1["answer__outputs"]
h_src = p1["source__hidden"]

# Mahalanobis distance of each sample x_n under N(mu, Sigma)
dx = X - mu[None, :]
Sinv = np.linalg.inv(Sigma)
mahal2 = np.einsum('ni,ij,nj->n', dx, Sinv, dx)
# Also projection onto top-3 eigenvectors of Sigma
ev, evec = np.linalg.eigh(Sigma)
proj_top3 = (dx @ evec[:, -3:]) / np.sqrt(ev[-3:])[None, :]

# Output and hidden norms from Pass 1
y_norm2 = np.sum((y_src - be2[None, :])**2, axis=1) / np.sum(g2**2)
err_norm2 = np.sum((y_ans - y_src)**2, axis=1) / np.sum(g2**2)
h_norm2 = np.sum((h_src - mu_h[None, :])**2, axis=1) / np.trace(Ch)

print("Sample | mahal2 (E=12) | ||top3_z||^2 (E=3) | ||y-be2||^2/||g2||^2 | ||y'-y||^2/||g2||^2 | ratio err/y | ||h-mu_h||^2/tr(Ch)")
for n in range(len(X)):
    z3 = np.sum(proj_top3[n]**2)
    print(f"  {n:2d}   | {mahal2[n]:13.3f} | {z3:16.3f} | {y_norm2[n]:20.4f} | {err_norm2[n]:19.5f} | {err_norm2[n]/y_norm2[n]:11.5f} | {h_norm2[n]:19.4f}")

# Check which hidden units are unusually active in sample 4 vs mu_h + std
std_h = np.sqrt(np.diag(Ch))
z_h4 = (h_src[4] - mu_h) / std_h
top_h4 = np.argsort(np.abs(z_h4))[::-1][:10]
print("\nSample 4 top standardized hidden units (h_i - mu_h_i) / std_h_i:")
for idx in top_h4:
    print(f"  unit {idx:2d}: h={h_src[4, idx]:.4f}, mu_h={mu_h[idx]:.4f}, std_h={std_h[idx]:.4f}, z={z_h4[idx]:.2f}")

# Check per-output error on sample 4
e4 = (y_ans[4] - y_src[4])**2
top_y4 = np.argsort(e4)[::-1][:8]
print("\nSample 4 top output squared errors:")
for j in top_y4:
    print(f"  out {j:2d}: (y'-y)^2={e4[j]:.4f}, y_src={y_src[4,j]:.3f}, y_ans={y_ans[4,j]:.3f}, g2={g2[j]:.3f}")
