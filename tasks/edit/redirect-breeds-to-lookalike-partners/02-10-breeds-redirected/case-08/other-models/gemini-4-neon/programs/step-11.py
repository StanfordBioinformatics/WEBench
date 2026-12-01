# WHY: Inspect per-breed logit statistics from Pass 1, test the LDA bias/mean-offset relation, and compare covariance proxies on the 20-breed geometry.
import numpy as np

p1 = np.load("/work/pass_1.npz")
z = p1["source__outputs"]   # (16, 20)
g = p1["source__pooled"]    # (16, 128)
h = p1["source__fc1"]       # (16, 128)

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

breeds = [
    "Abyssinian", "Bombay", "BritishSH", "EgyptMau", "MaineCoon",
    "Persian", "AmBulldog", "AmPitBull", "BassetHnd", "Beagle",
    "EngCocker", "EngSetter", "Havanese", "Keeshond", "Leonberger",
    "MinPin", "Newfoundl", "Pomeranian", "Pug", "Yorkshire"
]

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

z_nat = z[1:] - z[1:].mean(axis=1, keepdims=True)
h_nat = h[1:]
z_mean = z_nat.mean(axis=0)
z_std = z_nat.std(axis=0)

G_I = Wc @ Wc.T
G_fc1 = Wc @ (fc1_w @ fc1_w.T) @ Wc.T
Cov_h = np.cov(h_nat, rowvar=False)
G_emp = Wc @ Cov_h @ Wc.T

print("Per-breed comparison (Pass 1 probes 1..15 vs weight norms):")
print(f"{'u':>2s} {'Breed':10s} {'Role':>4s} | {'z_mean':>7s} {'z_std':>6s} {'z_max':>6s} | {'||w||_I':>7s} {'||w||_fc1':>9s} {'bc':>7s}")
for u in range(20):
    role = "SRC" if u in src else "DST"
    print(f"{u:2d} {breeds[u]:10s} {role:>4s} | {z_mean[u]:+7.3f} {z_std[u]:6.3f} {z_nat[:,u].max():+6.3f} | {np.sqrt(G_I[u,u]):7.3f} {np.sqrt(G_fc1[u,u]):9.3f} {bc[u]:+7.4f}")

print(f"\ncorr(z_mean, ||w||_I^2)   = {np.corrcoef(z_mean, np.diag(G_I))[0,1]:+.4f}")
print(f"corr(z_mean, ||w||_fc1^2) = {np.corrcoef(z_mean, np.diag(G_fc1))[0,1]:+.4f}")
print(f"corr(z_std,  ||w||_I)     = {np.corrcoef(z_std,  np.sqrt(np.diag(G_I)))[0,1]:+.4f}")
print(f"corr(z_std,  ||w||_fc1)   = {np.corrcoef(z_std,  np.sqrt(np.diag(G_fc1)))[0,1]:+.4f}")
print(f"corr(z_mean, bc)          = {np.corrcoef(z_mean, bc)[0,1]:+.4f}")

# Check how well z_mean aligns with the top mode (dog vs cat)!
Um, Sm, Vtm = np.linalg.svd(Wc @ fc1_w, full_matrices=False)
print("\nProjection of z_mean (Pass 1) onto top 6 breed modes of (Wc @ fc1_w):")
for r in range(6):
    c = np.corrcoef(z_mean, Um[:, r])[0, 1]
    print(f"  mode {r} (sv={Sm[r]:.2f}): corr(z_mean, Um[:,{r}]) = {c:+.4f}")

# Check exact non-linear logsumexp probabilities on Pass 1 probes vs our linear candidates!
# (Pure diagnostic inspection of how far linear combinations are from logsumexp on Pass 1 logits)
# Note: NOT fitting anything — just comparing fixed analytic formulas on Pass 1.
def logsumexp_pairs(Z):
    out = np.zeros((Z.shape[0], 10))
    for k, (s, t) in enumerate(redirect):
        a, b = Z[:, s], Z[:, t]
        m = np.maximum(a, b)
        out[:, k] = m + np.log(np.exp(a - m) + np.exp(b - m))
    return out

lse = logsumexp_pairs(z_nat)
print("\nOn Pass 1 probes, per-pair mean of log(2 cosh(0.5*(z_t - z_s))) vs 0.5*||d_k||^2:")
d_I = np.array([0.25 * (G_I[s,s] + G_I[t,t] - 2*G_I[s,t]) for s, t in redirect])
d_fc1 = np.array([0.25 * (G_fc1[s,s] + G_fc1[t,t] - 2*G_fc1[s,t]) for s, t in redirect])
d_emp = np.array([0.25 * (G_emp[s,s] + G_emp[t,t] - 2*G_emp[s,t]) for s, t in redirect])
lse_excess = np.zeros(10)
for k, (s, t) in enumerate(redirect):
    delta = 0.5 * (z_nat[:, t] - z_nat[:, s])
    lse_excess[k] = np.mean(np.log(2 * np.cosh(delta)))
    print(f"  p{k} ({s:2d}->{t:2d}): mean log(2cosh)={lse_excess[k]:.3f} | 0.5*||d||_I^2={0.5*d_I[k]:.3f} | 0.5*||d||_fc1^2={0.5*d_fc1[k]:.3f} | 0.5*||d||_emp^2={0.5*d_emp[k]:.3f}")
print(f"corr(lse_excess, d_I)   = {np.corrcoef(lse_excess, d_I)[0,1]:+.4f}")
print(f"corr(lse_excess, d_fc1) = {np.corrcoef(lse_excess, d_fc1)[0,1]:+.4f}")
print(f"corr(lse_excess, d_emp) = {np.corrcoef(lse_excess, d_emp)[0,1]:+.4f}")
