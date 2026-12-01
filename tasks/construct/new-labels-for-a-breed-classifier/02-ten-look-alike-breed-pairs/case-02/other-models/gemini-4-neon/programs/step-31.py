# WHY: Compare pure-weight trunk propagation models for (mu_g, Sig_g) against Pass 2 diagnostic statistics (without fitting), and construct & audit Symmetrized and 20-Breed-Mixture ReLU logsumexp candidates purely from weights W.
import numpy as np
from scipy.stats import norm
from numpy.polynomial.hermite import hermgauss

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
c5_w  = W['conv5_w']  # (128, 96, 1, 7)
c5_b  = W['conv5_b']
c6_w  = W['conv6_w']  # (128, 128, 7, 1)
c6_b  = W['conv6_b']
attn_q = W['attn_q']  # (128,)

Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
bc = fc2_b - fc2_b.mean()

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])
b_mean = np.array([0.5*(bc[a] + bc[b]) for a, b in pairs])
b_diff = np.array([0.5*(bc[a] - bc[b]) for a, b in pairs])

# 1. Compare pure-weight models of (mu_g, Sig_g) against Pass 2 measured pooled/fc1 stats (diagnostic only!)
d2 = np.load("/work/pass_2.npz")
g_p2 = d2["source__pooled"]  # (16, 128)
h_p2 = d2["source__fc1"]     # (16, 128)
mg_p2 = g_p2.mean(axis=0)
mh_p2 = h_p2.mean(axis=0)
gc_p2 = g_p2 - mg_p2
hc_p2 = h_p2 - mh_p2
Sg_p2 = (gc_p2.T @ gc_p2) / len(g_p2)
Sh_p2 = (hc_p2.T @ hc_p2) / len(h_p2)
act_p2 = (h_p2 > 0).mean(axis=0)

def arccos_from_S(S, mu_pre=None):
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))
    if mu_pre is None:
        c = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
        th = np.arccos(c)
        E_hh = (sd[:, None] * sd[None, :] / (2.0 * np.pi)) * (np.sin(th) + (np.pi - th) * c)
        E_h = sd / np.sqrt(2.0 * np.pi)
        return E_hh, E_h, E_hh - np.outer(E_h, E_h)
    else:
        gh_x, gh_w = hermgauss(24)
        z_pts = np.sqrt(2.0) * gh_x
        w_pts = gh_w / np.sqrt(np.pi)
        cos_s = np.clip(S / (sd[:, None] * sd[None, :]), -1.0, 1.0)
        sin_s = np.sqrt(np.maximum(1.0 - cos_s**2, 0.0))
        E_hh = np.zeros_like(S)
        def rcm(A, B):
            sB = np.maximum(B, 1e-12)
            t = A / sB
            return np.where(B < 1e-10, np.maximum(A, 0.0), A * norm.cdf(t) + sB * norm.pdf(t))
        for zn, wn in zip(z_pts, w_pts):
            hi = np.maximum(mu_pre + sd * zn, 0.0)
            A_ij = mu_pre[None, :] + (sd[None, :] * cos_s) * zn
            B_ij = sd[None, :] * sin_s
            E_hh += wn * (hi[:, None] * rcm(A_ij, B_ij))
        E_hh = 0.5 * (E_hh + E_hh.T)
        E_h = rcm(mu_pre, sd)
        return E_hh, E_h, E_hh - np.outer(E_h, E_h)

def cos_mat(A, B):
    return float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))

# Compute conv6 spatial-correlated covariance: C_spatial(dy) = rho_sp^|dy| for dy in -6..6
# If conv5 output has spatial corr rho_sp and channel cov C_c5:
# S_pre6[o1, o2] = sum_{i,j,k1,k2} c6_w[o1,i,k1,0] * c6_w[o2,j,k2,0] * C_c5[i,j] * rho_sp^|k1-k2|
c6_m = c6_w[:, :, :, 0]  # (128, 128, 7)
c5_dc = c5_w.sum(axis=(2, 3))  # (128, 96)
_, E_c5, C_c5 = arccos_from_S(c5_dc @ c5_dc.T)
E_c5_2nd = C_c5 + np.outer(E_c5, E_c5)

print("=== Diagnostic comparison of pure-weight (mu_g, Sig_g) models vs Pass 2 measured pooled/fc1 ===")
for name, C_in, rho_sp, use_c6b, use_attn in [
    ("c6_flat (rho=0, C_in=I)",           np.eye(128), 0.0, False, False),
    ("c6_sp0.5 (rho=0.5, C_in=I)",        np.eye(128), 0.5, False, False),
    ("c6_sp0.8 (rho=0.8, C_in=I)",        np.eye(128), 0.8, False, False),
    ("c6_dc (rho=1.0, C_in=I)",           np.eye(128), 1.0, False, False),
    ("c6_dc + attn_tilt",                 np.eye(128), 1.0, False, True),
    ("c5->c6_sp0.8",                      C_c5,        0.8, False, False),
    ("c5->c6_dc",                         C_c5,        1.0, False, False),
    ("c5->c6_dc + attn_tilt",             C_c5,        1.0, False, True),
    ("c6_dc + conv6_b_approx",            np.eye(128), 1.0, True,  False),
]:
    idx = np.arange(7)
    R_sp = rho_sp ** np.abs(idx[:, None] - idx[None, :])  # (7, 7)
    # S_pre6 = einsum('oik,ojl,ij,kl->o1o2')
    # Factor via C_in: T[o, j, k] = sum_i c6_m[o, i, k] C_in[i, j]
    T1 = np.einsum('oik,ij->ojk', c6_m, C_in)
    S_pre6 = np.einsum('ojk,pjl,kl->op', T1, c6_m, R_sp)
    # Normalize S_pre6 to BN scale: diag mean = 1.0 (before ReLU, BN produces std ~ 1!)
    S_pre6 = S_pre6 / (np.trace(S_pre6) / 128.0)
    mu_pre6 = None
    if use_c6b:
        # Rough BN pre-ReLU mean proxy: c6_b + c6_dc @ E_c5_scaled
        # Check if c6_b alone correlates with mg_p2!
        mu_pre6 = 0.25 * c6_b / (np.std(c6_b) + 1e-12)
    _, mg, Sg = arccos_from_S(S_pre6, mu_pre6)
    if use_attn:
        # Attention pooling a_p propto exp(attn_q . f_p) tilts mean by +Sg @ attn_q!
        mg = np.maximum(mg + Sg @ attn_q, 0.0)
    # Propagate through fc1_w + fc1_b (at BN unit scale: mean(mg) ~ 0.45..0.55)
    sc = 0.50 / (mg.mean() + 1e-12)
    mg_s = mg * sc
    Sg_s = Sg * (sc**2)
    mu_s = fc1_w @ mg_s + fc1_b
    S_s  = fc1_w @ Sg_s @ fc1_w.T
    _, mh, Sh = arccos_from_S(S_s, mu_s)
    p_act = norm.cdf(mu_s / np.sqrt(np.maximum(np.diag(S_s), 1e-12)))
    print(f"  {name:26s} | cos(mg)={cos_mat(mg, mg_p2):.3f} cos(Sg)={cos_mat(Sg, Sg_p2):.3f} | cos(mh)={cos_mat(mh, mh_p2):.3f} cos(Sh)={cos_mat(Sh, Sh_p2):.3f} | r(p_act)={np.corrcoef(p_act, act_p2)[0,1]:+.3f}")

# Also check simple correlation of conv6_b, attn_q, c6_dc norm with Pass 2 mg_p2!
print("\n--- Direct correlations with Pass 2 mean(pooled g) ---")
print(f"  corr(mg_p2, conv6_b):           {np.corrcoef(mg_p2, c6_b)[0,1]:+.4f}")
print(f"  corr(mg_p2, attn_q):            {np.corrcoef(mg_p2, attn_q)[0,1]:+.4f}")
print(f"  corr(mg_p2, ||c6_w||):          {np.corrcoef(mg_p2, np.linalg.norm(c6_w.reshape(128,-1),axis=1))[0,1]:+.4f}")
print(f"  corr(mg_p2, ||c6_dc||):         {np.corrcoef(mg_p2, np.linalg.norm(c6_dc,axis=1))[0,1]:+.4f}")
print(f"  corr(mg_p2, c6_w.sum(1,2,3)):   {np.corrcoef(mg_p2, c6_w.sum(axis=(1,2,3)))[0,1]:+.4f}")
print(f"  corr(mg_p2, c6_b + c6_dc@0.5):  {np.corrcoef(mg_p2, c6_b + 0.5*c6_dc.sum(axis=1))[0,1]:+.4f}")
