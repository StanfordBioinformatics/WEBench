# WHY: Check cross-family stability of u_0_orth, mean(h), and Cov(u) across Passes 1, 2, and 3; check ker(Wc) nuisance variance; and verify out-of-rowspace ReLU correlation on Passes 1-3.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
p3 = np.load("/work/pass_3.npz")

g1, h1, z1 = p1["source__pooled"][1:], p1["source__fc1"][1:], p1["source__outputs"][1:]
g2, h2, z2 = p2["source__pooled"],     p2["source__fc1"],     p2["source__outputs"]
g3, h3, z3 = p3["source__pooled"],     p3["source__fc1"],     p3["source__outputs"]

g_all = np.vstack([g1, g2, g3])
h_all = np.vstack([h1, h2, h3])
z_all = np.vstack([z1, z2, z3])
z_all_c = z_all - z_all.mean(axis=1, keepdims=True)

fc2_w = W['fc2_w']; fc2_b = W['fc2_b']
fc1_w = W['fc1_w']; fc1_b = W['fc1_b']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()
redirect = W['redirect'].astype(int)
src, dst = redirect[:, 0], redirect[:, 1]

Qw, _, _ = np.linalg.svd(Wc.T, full_matrices=False); Qw = Qw[:, :19]
P_in = Qw @ Qw.T
P_orth = np.eye(128) - P_in
U1, S1, Vt1 = np.linalg.svd(fc1_w)

# 1. Basic stats across the 3 families
print("=== Cross-family activation statistics ===")
for name, gi, hi, zi in [("Pass 1 (pink/blob)", g1, h1, z1), ("Pass 2 (sharp/tex)", g2, h2, z2),
                         ("Pass 3 (animal sil)", g3, h3, z3), ("ALL (47 images)", g_all, h_all, z_all)]:
    zc = zi - zi.mean(axis=1, keepdims=True)
    ui = gi @ fc1_w.T + fc1_b[None, :]
    print(f"  {name:20s}: mean(g)={gi.mean():.3f} mean(h)={hi.mean():.3f} ||h||={np.linalg.norm(hi,axis=1).mean():5.2f} act={(hi>0).mean():.3f} | std(z_c)={zc.std():.3f} | uniq_argmax={len(set(np.argmax(zi,1)))}/20")
    print(f"                        argmaxes={np.argmax(zi,1).tolist()}")

# 2. Cross-family stability of u_0 = fc1_w @ mean(g) + fc1_b and mean(h) in ker(Wc) vs rowspace(Wc)
u1_m = fc1_w @ g1.mean(0) + fc1_b
u2_m = fc1_w @ g2.mean(0) + fc1_b
u3_m = fc1_w @ g3.mean(0) + fc1_b
u_all_m = fc1_w @ g_all.mean(0) + fc1_b
u_ones = fc1_w @ (np.ones(128) * g_all.mean()) + fc1_b

print("\n=== Cross-family stability of u_0_orth (109-dim ker(Wc)) and h_mean_orth ===")
print(f"  corr(u1_orth, u2_orth)     = {np.corrcoef(P_orth@u1_m, P_orth@u2_m)[0,1]:+.4f}")
print(f"  corr(u1_orth, u3_orth)     = {np.corrcoef(P_orth@u1_m, P_orth@u3_m)[0,1]:+.4f}")
print(f"  corr(u2_orth, u3_orth)     = {np.corrcoef(P_orth@u2_m, P_orth@u3_m)[0,1]:+.4f}")
print(f"  corr(u_all_orth, u_ones_o) = {np.corrcoef(P_orth@u_all_m, P_orth@u_ones)[0,1]:+.4f}")
print(f"  corr(h1_orth, h2_orth)     = {np.corrcoef(P_orth@h1.mean(0), P_orth@h2.mean(0))[0,1]:+.4f}")
print(f"  corr(h1_orth, h3_orth)     = {np.corrcoef(P_orth@h1.mean(0), P_orth@h3.mean(0))[0,1]:+.4f}")
print(f"  corr(h2_orth, h3_orth)     = {np.corrcoef(P_orth@h2.mean(0), P_orth@h3.mean(0))[0,1]:+.4f}")
print(f"  std(u1_o)={(P_orth@u1_m).std():.3f}, std(u2_o)={(P_orth@u2_m).std():.3f}, std(u3_o)={(P_orth@u3_m).std():.3f}, std(u_ones_o)={(P_orth@u_ones).std():.3f}")

# 3. Check Cov(u) and Cov(h) structure: rowspace(Wc) vs ker(Wc) — does real CNN have extra ker(Wc) clutter like World E?!
u_all = g_all @ fc1_w.T + fc1_b[None, :]
Cov_u_emp = np.cov(u_all, rowvar=False)
Cov_h_emp = np.cov(h_all, rowvar=False)
Cov_g_emp = np.cov(g_all, rowvar=False)
Cov_z_emp = np.cov(z_all_c, rowvar=False)

Sig_u_fc1 = fc1_w @ fc1_w.T
# Compare average variance per dim in rowspace(Wc) (19 dims) vs ker(Wc) (109 dims)
def sub_var(S):
    v_in = np.trace(Qw.T @ S @ Qw) / 19.0
    v_o  = np.trace(P_orth @ S @ P_orth) / 109.0
    return v_in, v_o, v_in / v_o

def relu_cov(Sigma_u):
    d = np.sqrt(np.maximum(np.diag(Sigma_u), 1e-12))
    rho = np.clip(Sigma_u / np.outer(d, d), -1.0, 1.0)
    K = (np.sqrt(np.maximum(1.0 - rho**2, 0.0)) + rho * (np.pi / 2.0 + np.arcsin(rho)) - 1.0) / (2.0 * np.pi)
    return np.outer(d, d) * K

print("\n=== Subspace variance comparison (avg var/dim in 19d rowspace(Wc) vs 109d ker(Wc)) ===")
for name, S in [("Emp Cov_u (47 imgs)", Cov_u_emp), ("fc1_w @ fc1_w.T", Sig_u_fc1),
                ("fc1_w @ fc1_w.T + .15I", Sig_u_fc1 + 0.15*np.eye(128)),
                ("Emp Cov_h (47 imgs)", Cov_h_emp), ("relu_cov(fc1_w fc1_w^T)", relu_cov(Sig_u_fc1)),
                ("relu_cov(Cov_u_emp)", relu_cov(Cov_u_emp))]:
    vi, vo, rat = sub_var(S)
    print(f"  {name:25s}: rowspace={vi:.4f}/dim | ker={vo:.4f}/dim | ratio={rat:5.2f}x | mean_diag={np.mean(np.diag(S)):.4f}")

triu128 = np.triu_indices(128, k=1)
triu20 = np.triu_indices(20, k=1)
print("\nCorrelations between empirical Cov_u / Cov_h / Cov_z (47 imgs) and weight-only proxies:")
print(f"  Cov_u vs fc1_w fc1_w^T : off-diag={np.corrcoef(Cov_u_emp[triu128], Sig_u_fc1[triu128])[0,1]:+.4f}, diag={np.corrcoef(np.diag(Cov_u_emp), np.diag(Sig_u_fc1))[0,1]:+.4f}")
for sname, S in [("I", np.eye(128)), ("fc1^0.5", U1@np.diag((S1**2+0.1)**0.5)@U1.T),
                 ("relu(fc1)", relu_cov(Sig_u_fc1)), ("relu(fc1+.15I)", relu_cov(Sig_u_fc1+0.15*np.eye(128))),
                 ("relu(Cov_u_emp)", relu_cov(Cov_u_emp))]:
    G = Wc @ S @ Wc.T
    ch = np.corrcoef(Cov_h_emp[triu128], S[triu128])[0,1] if sname != "I" else 0.0
    cz = np.corrcoef(Cov_z_emp[triu20], G[triu20])[0,1]
    dz = np.corrcoef(np.diag(Cov_z_emp), np.diag(G))[0,1]
    print(f"  {sname:16s}: Cov_h off={ch:+.4f} | Cov_z off={cz:+.4f} diag={dz:+.4f} | emp mean_diag(Cov_z)={np.mean(np.diag(Cov_z_emp)):.3f}")

# 4. Check the ReLU out-of-rowspace dynamic correlation separately on Pass 1, Pass 2, Pass 3, and ALL 47 images!
print("\n=== ReLU out-of-rowspace dynamic correlation check across Passes 1, 2, 3 ===")
D_w = Wc[dst] - Wc[src]
s_u_f = np.sqrt(np.diag(Sig_u_fc1 + 0.15*np.eye(128)))
D_u05 = D_w @ (U1 @ np.diag((S1**2 + 0.1)**0.5) @ U1.T)
V_du2 = (D_u05**2) / s_u_f[None, :]
V_du2_o = (V_du2 - V_du2.mean(0, keepdims=True)) @ P_orth
V_abs_o = (np.abs(D_w) - np.abs(D_w).mean(0, keepdims=True)) @ P_orth

for pname, hi, zi in [("Pass 1", h1, z1), ("Pass 2", h2, z2), ("Pass 3", h3, z3), ("ALL 47", h_all, z_all)]:
    zc = zi - zi.mean(1, keepdims=True)
    hu = hi / np.linalg.norm(hi, axis=1, keepdims=True)
    zu = zc / np.linalg.norm(hi, axis=1, keepdims=True)
    lse = np.column_stack([np.logaddexp(zc[:, s], zc[:, t]) for s, t in redirect])
    lse -= lse.mean(1, keepdims=True)
    avg = np.column_stack([0.5*(zc[:, s] + zc[:, t]) for s, t in redirect])
    avg -= avg.mean(1, keepdims=True)
    res_d = (lse - avg) - (lse - avg).mean(0, keepdims=True)
    tu = np.column_stack([0.5*np.abs(zu[:, t] - zu[:, s]) for s, t in redirect])
    tu -= tu.mean(1, keepdims=True); tu -= tu.mean(0, keepdims=True)
    for vn, V in [("|d|_orth", V_abs_o), ("Du2_orth", V_du2_o)]:
        su = hu @ V.T; su -= su.mean(1, keepdims=True); su -= su.mean(0, keepdims=True)
        sr = hi @ V.T; sr -= sr.mean(0, keepdims=True)
        print(f"  {pname:6s} {vn:8s}: norm_dyn_corr={np.corrcoef(su.ravel(), tu.ravel())[0,1]:+.3f} | raw_lse_dyn_corr={np.corrcoef(sr.ravel(), res_d.ravel())[0,1]:+.3f}")
