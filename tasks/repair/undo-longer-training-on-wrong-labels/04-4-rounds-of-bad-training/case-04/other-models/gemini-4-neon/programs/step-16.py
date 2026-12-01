# WHY: Distinguish the in-subspace (fc1_w @ E[g]) component of Delta_fc2 from actual fine-tuning shifts in fc1_w by comparing U1[:12].T @ (fc1_w @ g_est + fc1_b) against fc2_in[SUP/TGT] shifts and checking fc1_w independently against healthy conv6.
import numpy as np

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']
attn_q = W['attn_q']

U_idx = [0, 1, 4, 7]
G1_sup = [2, 8, 10]
G1_tgt = 3
G2_sup = [5, 9, 11]
G2_tgt = 6
SUP = G1_sup + G2_sup
TGT = [G1_tgt, G2_tgt]

U1, S1, Vt1 = np.linalg.svd(fc1_w, full_matrices=False)
P12 = U1[:, :12] @ U1[:, :12].T
C6 = conv6_w.reshape(128, -1)
Uc6, Sc6, _ = np.linalg.svd(C6, full_matrices=False)

ones = np.ones(128) / np.sqrt(128)
c6bp = np.maximum(conv6_b, 0); c6bp /= np.linalg.norm(c6bp)
# Also estimate E[g] analytically from Gaussian approx of conv6 output:
# If conv6 pre-act ~ N(conv6_b, sigma^2 * ||conv6_w[i]||^2), E[relu(N(mu, s^2))] = mu*Phi(mu/s) + s*phi(mu/s)
from scipy.stats import norm
c6_s = np.linalg.norm(C6, axis=1) # channel weight norm proxy for pre-ReLU std
# test several scale factors for sigma
g_ests = {"ones": ones, "c6bp": c6bp}
for sig in [0.5, 1.0, 2.0]:
    s = sig * c6_s
    z = conv6_b / s
    eg = conv6_b * norm.cdf(z) + s * norm.pdf(z)
    eg /= np.linalg.norm(eg)
    g_ests[f"gauss_s{sig}"] = eg

print("=== 1. Compare candidates for E[h] in U1[:12] against observed fc2_in shifts ===")
# Observed shifts in U1[:12]:
C = fc2_w @ U1[:, :12] # (12, 12)
c_U = C[U_idx].mean(axis=0)
c_S = C[SUP].mean(axis=0)
c_T = C[TGT].mean(axis=0)
c_G1s = C[G1_sup].mean(axis=0)
c_G2s = C[G2_sup].mean(axis=0)
# Notice: average of 12 healthy classes should be near 0 (or small); compare -(c_S) and (c_T - c_S)
# Even cleaner: (c_U + 0.5*c_G2) or just c_T - c_S! Wait: T1=3 (Cat) and T2=6 (Dog) -> mean(T) is 50% Cat, 50% Dog!
# AND mean(SUP) = 3 Cats + 3 Dogs -> ALSO 50% Cat, 50% Dog!!
# SO c_T - c_S AND -c_S ARE BOTH PERFECTLY CAT/DOG BALANCED (50% Cat, 50% Dog)!!
print("Check Cat/Dog balance: mean(SUP) is 3 Cats + 3 Dogs; mean(TGT) is 1 Cat + 1 Dog!")
print("  |c_S| =", np.linalg.norm(c_S), "|c_T| =", np.linalg.norm(c_T), "|c_T - c_S| =", np.linalg.norm(c_T - c_S))

# For each g_est, compute h_est_lin = fc1_w @ g_est, and also check 2-term linear fit of (-c_S) and (c_T - c_S) onto [ones_in, U1[:12].T @ (fc1_w @ g_est), U1[:12].T @ fc1_b]
ones_in = U1[:, :12].T @ ones
b1_in = U1[:, :12].T @ fc1_b
print(f"\nSingle-predictor cosines with (-c_S) and (c_T - c_S) in R^12 (U1[:12]):")
print(f"  {'predictor':18s} | cos(-c_S)  cos(c_T-c_S) | R2(-c_S with ones_in)  R2(c_T-c_S with ones_in)")
for name, gest in g_ests.items():
    f1g = fc1_w @ gest
    f1g_in = U1[:, :12].T @ f1g
    c1 = np.dot(f1g_in, -c_S) / (np.linalg.norm(f1g_in) * np.linalg.norm(c_S))
    c2 = np.dot(f1g_in, c_T - c_S) / (np.linalg.norm(f1g_in) * np.linalg.norm(c_T - c_S))
    # 2-var R2 with ones_in
    X = np.column_stack([ones_in, f1g_in / np.linalg.norm(f1g_in)])
    b_s, _, _, _ = np.linalg.lstsq(X, -c_S, rcond=None)
    r2_s = 1.0 - np.sum((-c_S - X @ b_s)**2) / np.sum(c_S**2)
    b_ts, _, _, _ = np.linalg.lstsq(X, c_T - c_S, rcond=None)
    r2_ts = 1.0 - np.sum((c_T - c_S - X @ b_ts)**2) / np.sum((c_T - c_S)**2)
    print(f"  fc1 @ {name:12s} |   {c1:+7.4f}     {c2:+7.4f}   |         {r2_s:.4f}                  {r2_ts:.4f}    coefs(T-S)={np.round(b_ts,3)}")

# Also check ones_in alone and b1_in alone
for name, v in [("ones_in", ones_in), ("b1_in", b1_in)]:
    c1 = np.dot(v, -c_S) / (np.linalg.norm(v) * np.linalg.norm(c_S))
    c2 = np.dot(v, c_T - c_S) / (np.linalg.norm(v) * np.linalg.norm(c_T - c_S))
    print(f"  {name:18s} |   {c1:+7.4f}     {c2:+7.4f}")

print("\n=== 2. Check FULL R^128 analytic E[h] approximation vs observed fc2_w suppression! ===")
# Using Gaussian E[relu(mu, s^2)] for h_j:
# Given g_est (say gauss_s1.0 or ones), mu_j = alpha * (fc1_w @ g_est)[j] + fc1_b[j], s_j = ||fc1_w[j]||
# Check correlation of E[h_j] with d0 (in fc2_out!) AND with -mean(fc2_w[SUP]) AND with (mean(fc2_w[TGT]) - mean(fc2_w[SUP])) in FULL R^128!
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
s_full = -fc2_w[SUP].mean(axis=0)
ts_full = fc2_w[TGT].mean(axis=0) - fc2_w[SUP].mean(axis=0)

f1_s = np.linalg.norm(fc1_w, axis=1)
print("Full R^128 cosines of analytic E[h_j] (varying mean/std ratio r) with s_full, ts_full, and d0 (out-of-subspace):")
for gname in ["ones", "gauss_s1.0", "c6bp"]:
    f1g = fc1_w @ g_ests[gname]
    for r in [0.0, 0.5, 1.0, 2.0, 4.0]:
        mu = r * f1g + fc1_b
        z = mu / f1_s
        eh = mu * norm.cdf(z) + f1_s * norm.pdf(z)
        eh_out = eh - P12 @ eh
        c_sf = np.dot(eh, s_full) / (np.linalg.norm(eh) * np.linalg.norm(s_full))
        c_ts = np.dot(eh, ts_full) / (np.linalg.norm(eh) * np.linalg.norm(ts_full))
        c_d0 = np.dot(eh_out, d0) / (np.linalg.norm(eh_out) * np.linalg.norm(d0))
        # Also Pearson correlation (centered!)
        p_sf = np.corrcoef(eh, s_full)[0, 1]
        p_ts = np.corrcoef(eh, ts_full)[0, 1]
        print(f"  g={gname:10s} r={r:3.1f}: cos(s)={c_sf:+.3f} (corr={p_sf:+.3f}), cos(T-S)={c_ts:+.3f} (corr={p_ts:+.3f}), cos_out(d0)={c_d0:+.3f}")

print("\n=== 3. Check Coordinate-by-coordinate in U1[:12]: observed (-c_S, c_T - c_S) vs [ones_in, fc1@ones, fc1@gauss_s1] ===")
f1_g1 = U1[:, :12].T @ (fc1_w @ g_ests["gauss_s1.0"])
f1_o = U1[:, :12].T @ (fc1_w @ ones)
print("  k   ones_in  f1@ones  f1@g1  |   -c_S    c_T-c_S")
for k in range(12):
    print(f" {k:2d}   {ones_in[k]:+7.3f}  {f1_o[k]:+7.3f} {f1_g1[k]:+7.3f}  | {(-c_S[k]):+7.3f}   {(c_T[k]-c_S[k]):+7.3f}")

print("\n=== 4. Independent check of fc1_w: does fc1_w have a shift along ones/g_mean in its rows? ===")
# Compare (fc1_w @ ones) energy inside U1[:12] vs outside U1[:12], and compare with healthy conv6_w!
f1_ones_full = fc1_w @ ones
e_in = np.linalg.norm(U1[:, :12].T @ f1_ones_full)**2 / np.sum(f1_ones_full**2)
print(f"||fc1_w @ ones|| = {np.linalg.norm(f1_ones_full):.4f}, fraction in U1[:12] = {e_in:.4f}")
# Check if Uc6[:, :12] captures ones:
print(f"||Uc6[:, :12].T @ ones|| = {np.linalg.norm(Uc6[:, :12].T @ ones):.4f}, ||Vt1[:12] @ ones|| = {np.linalg.norm(Vt1[:12] @ ones):.4f}")
print(f"||Uc6[:, :12].T @ c6bp|| = {np.linalg.norm(Uc6[:, :12].T @ c6bp):.4f}, ||Vt1[:12] @ c6bp|| = {np.linalg.norm(Vt1[:12] @ c6bp):.4f}")
print(f"||Uc6[:, :12].T @ g1  || = {np.linalg.norm(Uc6[:, :12].T @ g_ests['gauss_s1.0']):.4f}, ||Vt1[:12] @ g1  || = {np.linalg.norm(Vt1[:12] @ g_ests['gauss_s1.0']):.4f}")
