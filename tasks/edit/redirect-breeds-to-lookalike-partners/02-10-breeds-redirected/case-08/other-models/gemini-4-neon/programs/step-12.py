# WHY: Compute analytical post-ReLU covariance proxies from conv6_w and fc1_w, compare them to Pass 1 measurements, and compare candidate analytic head constructions across covariance models.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
conv6_w = W['conv6_w']  # (128, 128, 7, 1)
conv6_b = W['conv6_b']
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

# Exact Cho-Saul covariance of relu(u) for u ~ N(0, Sigma_u)
def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

# 1. Construct analytical weight-only covariance proxies for g and h
# conv6_w: (128, 128, 7, 1)
c6_flat = conv6_w.reshape(128, -1)         # (128, 896) spatially white input proxy
c6_dc = conv6_w.sum(axis=(2, 3))           # (128, 128) spatially smooth input proxy
Sig_f_white = relu_cov(c6_flat @ c6_flat.T)
Sig_f_dc = relu_cov(c6_dc @ c6_dc.T)

Sig_h_I = np.eye(128)
Sig_h_fc1_lin = fc1_w @ fc1_w.T
Sig_h_fc1_relu = relu_cov(fc1_w @ fc1_w.T)
Sig_h_c6w_relu = relu_cov(fc1_w @ Sig_f_white @ fc1_w.T)
Sig_h_c6dc_relu = relu_cov(fc1_w @ Sig_f_dc @ fc1_w.T)

# Compare against Pass 1 empirical Cov_h and Cov_z (15 probes)
p1 = np.load("/work/pass_1.npz")
g_nat = p1["source__pooled"][1:]
h_nat = p1["source__fc1"][1:]
z_nat = p1["source__outputs"][1:]
z_nat = z_nat - z_nat.mean(axis=1, keepdims=True)

Cov_g = np.cov(g_nat, rowvar=False)
Cov_h = np.cov(h_nat, rowvar=False)
Cov_z = np.cov(z_nat, rowvar=False)

triu128 = np.triu_indices(128, k=1)
triu20 = np.triu_indices(20, k=1)

print("=== Comparison of analytical covariance proxies for g vs Pass 1 Cov_g ===")
for name, S in [("c6_white_lin", c6_flat @ c6_flat.T), ("c6_white_relu", Sig_f_white),
                ("c6_dc_lin", c6_dc @ c6_dc.T), ("c6_dc_relu", Sig_f_dc)]:
    c_off = np.corrcoef(Cov_g[triu128], S[triu128])[0, 1]
    c_diag = np.corrcoef(np.diag(Cov_g), np.diag(S))[0, 1]
    print(f"  {name:15s}: off-diag corr={c_off:+.4f}, diag corr={c_diag:+.4f}, mean_diag={np.mean(np.diag(S)):.4f} (emp={np.mean(np.diag(Cov_g)):.4f})")

print("\n=== Comparison of analytical covariance proxies for h & z vs Pass 1 Cov_h & Cov_z ===")
proxies = [
    ("I", Sig_h_I),
    ("fc1_lin", Sig_h_fc1_lin),
    ("fc1_relu", Sig_h_fc1_relu),
    ("c6w_fc1_relu", Sig_h_c6w_relu),
    ("c6dc_fc1_relu", Sig_h_c6dc_relu),
]
for name, S in proxies:
    G = Wc @ S @ Wc.T
    ch_off = np.corrcoef(Cov_h[triu128], S[triu128])[0, 1] if name != "I" else 0.0
    cz_off = np.corrcoef(Cov_z[triu20], G[triu20])[0, 1]
    cz_diag = np.corrcoef(np.diag(Cov_z), np.diag(G))[0, 1]
    # Also check eigenvalues of G (normalized by trace)
    ev = np.linalg.eigvalsh(G)[::-1]
    ev_ratio = ev[0] / ev[18]
    print(f"  {name:15s}: Cov_h off={ch_off:+.4f} | Cov_z off={cz_off:+.4f} diag={cz_diag:+.4f} | mean_diag(G)={np.mean(np.diag(G)):.4f} | cond(G)={ev_ratio:.1f}")

# Check also the variance along U1 modes for each proxy vs Pass 1!
U1, S1, Vt1 = np.linalg.svd(fc1_w)
print("\nNormalized variance profile along U1 modes (mean per mode, normalized so total trace = 1):")
for name, S in [("Pass1_Cov_h", Cov_h)] + proxies:
    Sn = S / np.trace(S)
    v = np.einsum('ij,jk,ik->i', U1.T, Sn, U1)
    bins = [np.mean(v[a:b])*128 for a, b in [(0,5), (5,10), (10,20), (20,60), (60,128)]]
    print(f"  {name:15s}: [0:5]={bins[0]:5.2f} [5:10]={bins[1]:5.2f} [10:20]={bins[2]:5.2f} [20:60]={bins[3]:5.2f} [60:128]={bins[4]:5.2f}")

# Check pair cosines and ||d||^2 under c6dc_fc1_relu and fc1_relu!
print("\nPair cosines & 0.5*||d||^2 (scaled so mean diag(G) = 3.773, matching Pass 1 Cov_z):")
A_D = np.zeros((10, 20))
for k, (s, t) in enumerate(redirect):
    A_D[k, t] = 0.5
    A_D[k, s] = -0.5

for name, S in [("I", Sig_h_I), ("fc1_relu", Sig_h_fc1_relu), ("c6w_fc1_relu", Sig_h_c6w_relu), ("c6dc_fc1_relu", Sig_h_c6dc_relu)]:
    G = Wc @ S @ Wc.T
    G_sc = G * (3.773 / np.mean(np.diag(G)))
    d2 = 0.5 * np.diag(A_D @ G_sc @ A_D.T)
    cos_p = [G[s,t] / np.sqrt(G[s,s]*G[t,t]) for s, t in redirect]
    print(f"  {name:15s}: 0.5||d||^2 = {np.round(d2, 2)}")
    print(f"                   pair cos  = {np.round(cos_p, 2)}")
