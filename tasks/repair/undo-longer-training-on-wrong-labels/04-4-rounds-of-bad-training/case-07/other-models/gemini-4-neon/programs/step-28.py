# WHY: Construct unbiased (zero self-correlation) estimators of the fine-tune shift in fc2_w (bulk + signal + group-specific), and diagnose whether fc1_w rotated or W2_sig shrank during fine-tuning.
import numpy as np

fc1_w   = W['fc1_w']
fc1_b   = W['fc1_b']
fc2_w   = W['fc2_w']
fc2_b   = W['fc2_b']
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q  = W['attn_q']

S_cat = [0, 5, 6]
S_dog = [4, 8, 11]
G_cat = [0, 5, 6, 9]
G_dog = [4, 8, 11, 3]
S_all = [0, 4, 5, 6, 8, 11]
A_all = [3, 9]
U_all = [1, 2, 7, 10]
cls_ord = [0, 5, 6, 9, 4, 8, 11, 3, 1, 2, 7, 10]
names_ord = ["0:Bi","5:Pe","6:Ra","9:Si","4:Ha","8:Sa","11:W","3:GP","1:Bo","2:BS","7:RB","10:S"]
name_map = dict(zip(cls_ord, names_ord))

U1, s1, Vt1 = np.linalg.svd(fc1_w)
P_sig = U1[:, :9] @ U1[:, :9].T
P_blk = U1[:, 9:] @ U1[:, 9:].T
W2_sig = fc2_w @ P_sig
W2_blk = fc2_w @ P_blk

# 1. Compare UNBIASED estimators of the bulk fine-tune direction in P_blk!
#    (a) -m_S_blk: mean of 6 suppressed classes in W2_blk (doesn't use A or U!)
#    (b) m_U_blk - m_S_blk: doesn't use A (9, 3) at all!
#    (c) m_A_blk - m_S_blk: doesn't use U at all!
#    (d) m_A_blk - m_U_blk: doesn't use S at all!
#    (e) h_blk (top SVD of W2_blk)
#    (f) P_blk @ ones (purely structural, doesn't use fc2_w at all!)
#    (g) P_blk @ norm(fc1_w @ conv6_w_flat) (purely structural ReLU-std profile from weights!)
c6_flat = conv6_w.reshape(128, -1)
fc1_c6_std = np.linalg.norm(fc1_w @ c6_flat, axis=1)  # std of pre-ReLU h_j under isotropic f5!
# Analytic Gaussian-ReLU mean proxy using only weight moments:
# g_mean_proxy: E[relu(N(conv6_b, ||conv6_w[k]||))] with scale factor s
from scipy.special import erf
def gauss_relu_mean(mu, sig):
    z = mu / (sig + 1e-12)
    phi = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    Phi = 0.5 * (1.0 + erf(z / np.sqrt(2)))
    return sig * phi + mu * Phi

c6_rn = np.linalg.norm(c6_flat, axis=1)
g_bar_c6 = gauss_relu_mean(conv6_b, c6_rn)  # purely from conv6 weights!
# Pre-ReLU mean and std of fc1:
h_mu_c6  = fc1_w @ g_bar_c6 + fc1_b
h_std_c6 = fc1_c6_std
h_bar_analytic = gauss_relu_mean(h_mu_c6, h_std_c6 * 0.5)  # scale 0.5 is just rough std ratio

def unit(v): return v / (np.linalg.norm(v) + 1e-12)

blk_vecs = {
    "-m_S_blk":   unit(-W2_blk[S_all].mean(0)),
    "U-S_blk":    unit(W2_blk[U_all].mean(0) - W2_blk[S_all].mean(0)),
    "A-S_blk":    unit(W2_blk[A_all].mean(0) - W2_blk[S_all].mean(0)),
    "A-U_blk":    unit(W2_blk[A_all].mean(0) - W2_blk[U_all].mean(0)),
    "Sc-Sd_blk":  unit(W2_blk[S_cat].mean(0) - W2_blk[S_dog].mean(0)),
    "P_blk@1":    unit(P_blk @ np.ones(128)),
    "P_blk@hbar": unit(P_blk @ h_bar_analytic),
}
print("=== Cosine similarity among bulk (U1[:, 9:]) shift estimators ===")
bnames = list(blk_vecs.keys())
print("           " + " ".join(f"{k:>10s}" for k in bnames))
for k1 in bnames:
    print(f"{k1:>10s} " + " ".join(f"{blk_vecs[k1]@blk_vecs[k2]:+10.3f}" for k2 in bnames))

# 2. Same check in SIGNAL subspace (U1[:, :9])!
sig_vecs = {
    "A-S_sig":    unit(W2_sig[A_all].mean(0) - W2_sig[S_all].mean(0)),
    "9-Sc_sig":   unit(W2_sig[9] - W2_sig[S_cat].mean(0)),
    "3-Sd_sig":   unit(W2_sig[3] - W2_sig[S_dog].mean(0)),
    "P_sig@fc1_1":unit(P_sig @ (fc1_w @ np.ones(128))),
    "P_sig@fc1_gb":unit(P_sig @ (fc1_w @ g_bar_c6)),
    "P_sig@fc1_rb":unit(P_sig @ (fc1_w @ np.maximum(conv6_b, 0))),
    "P_sig@hbar": unit(P_sig @ h_bar_analytic),
    "U-S_sig":    unit(W2_sig[U_all].mean(0) - W2_sig[S_all].mean(0)),
}
print("\n=== Cosine similarity among signal (U1[:, :9]) shift estimators ===")
snames = list(sig_vecs.keys())
print("            " + " ".join(f"{k:>11s}" for k in snames))
for k1 in snames:
    print(f"{k1:>12s}" + " ".join(f"{sig_vecs[k1]@sig_vecs[k2]:+11.3f}" for k2 in snames))

# 3. Check FULL 128D cosine of h_bar_analytic vs d_AS, d_9Sc, d_3Sd, and check EVERY class's projection onto h_bar_analytic!
print("\n=== Check purely-weight-derived h_bar_analytic (ZERO fc2_w used!!) vs fc2_w ===")
for scale in [0.1, 0.25, 0.5, 1.0, 2.0]:
    hb = unit(gauss_relu_mean(fc1_w @ g_bar_c6 + fc1_b, fc1_c6_std * scale))
    c_as = hb @ unit(fc2_w[A_all].mean(0) - fc2_w[S_all].mean(0))
    c_9s = hb @ unit(fc2_w[9] - fc2_w[S_cat].mean(0))
    c_3s = hb @ unit(fc2_w[3] - fc2_w[S_dog].mean(0))
    c_ms = hb @ unit(-fc2_w[S_all].mean(0))
    hb_s = unit(P_sig @ hb); hb_b = unit(P_blk @ hb)
    print(f"  std_scale={scale:4.2f} | cos(d_AS)={c_as:+.3f} cos(d_9Sc)={c_9s:+.3f} cos(d_3Sd)={c_3s:+.3f} cos(-m_S)={c_ms:+.3f} | sig_cos(A-S)={hb_s@sig_vecs['A-S_sig']:+.3f} blk_cos(A-S)={hb_b@blk_vecs['A-S_blk']:+.3f}")

# 4. Also check: in W2_blk, compare -m_S_cat_blk vs -m_S_dog_blk vs -m_U_blk vs m_A_blk!
#    How much do S_cat and S_dog DIFFER in W2_blk?
m_Sc_b = W2_blk[S_cat].mean(0)
m_Sd_b = W2_blk[S_dog].mean(0)
m_U_b  = W2_blk[U_all].mean(0)
m_9_b  = W2_blk[9]
m_3_b  = W2_blk[3]
print(f"\nIn W2_blk: ||m_Sc_b||={np.linalg.norm(m_Sc_b):.4f}, ||m_Sd_b||={np.linalg.norm(m_Sd_b):.4f}, cos(m_Sc_b, m_Sd_b)={unit(m_Sc_b)@unit(m_Sd_b):+.4f}")
print(f"  cos(m_9_b - m_Sc_b, m_3_b - m_Sd_b) = {unit(m_9_b - m_Sc_b) @ unit(m_3_b - m_Sd_b):+.4f}")
print(f"  cos(m_Sc_b - m_Sd_b, m_9_b - m_3_b) = {unit(m_Sc_b - m_Sd_b) @ unit(m_9_b - m_3_b):+.4f}")
print("  (Note: if cat-group and dog-group had distinct bulk shifts, m_Sc_b - m_Sd_b would be OPPOSITE to m_9_b - m_3_b!)")

# 5. Check the SAME test in W2_sig:
#    Is (m_Sc_s - m_Sd_s) opposite to (m_9_s - m_3_s)? No! Both Sc and 9 are cats, both Sd and 3 are dogs!
#    Instead check: (m_9_s - m_Sc_s) vs (m_Gc_s - m_Gd_s)!
m_Sc_s = W2_sig[S_cat].mean(0)
m_Sd_s = W2_sig[S_dog].mean(0)
m_Gc_s = W2_sig[G_cat].mean(0)
m_Gd_s = W2_sig[G_dog].mean(0)
print(f"\nIn W2_sig: ||m_Gc_s - m_Gd_s||={np.linalg.norm(m_Gc_s - m_Gd_s):.4f}")
print(f"  (W2_sig[9] - m_Sc_s) @ unit(m_Gc_s - m_Gd_s) = {(W2_sig[9] - m_Sc_s) @ unit(m_Gc_s - m_Gd_s):+.4f}")
print(f"  (W2_sig[3] - m_Sd_s) @ unit(m_Gd_s - m_Gc_s) = {(W2_sig[3] - m_Sd_s) @ unit(m_Gd_s - m_Gc_s):+.4f}")
print(f"  Wait - check EVERY class in G_cat and G_dog along unit(m_Gc_s - m_Gd_s):")
cd_u = unit(m_Gc_s - m_Gd_s)
for c in G_cat + G_dog + U_all:
    print(f"    {name_map[c]:>4s}: {W2_sig[c] @ cd_u:+.4f}")
