# WHY: Isolate genuine Delta_fc1_w using cleaned W_cl, test analytic per-breed E[h | c] predictions against target absorption in fc2_w[3,6] and non-uniform suppression in fc2_w[SUP], and quantify the negative-tail stretching of suppressed rows.
import numpy as np
from scipy.stats import norm

fc2_w = W['fc2_w'] # (12, 128)
fc2_b = W['fc2_b'] # (12,)
fc1_w = W['fc1_w'] # (128, 128)
fc1_b = W['fc1_b'] # (128,)
conv6_w = W['conv6_w']
conv6_b = W['conv6_b']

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

# Recompute h_hyb and W_cl
f1_ones = fc1_w @ ones
f1_s = np.linalg.norm(fc1_w, axis=1)
mu_eh = 1.5 * f1_ones + fc1_b
z_eh = mu_eh / f1_s
eh_unit = mu_eh * norm.cdf(z_eh) + f1_s * norm.pdf(z_eh)
eh_unit /= np.linalg.norm(eh_unit)
fc2_out = fc2_w - fc2_w @ P12
uo, so, vto = np.linalg.svd(fc2_out[SUP], full_matrices=False)
d0 = -vto[0] if (fc2_out[SUP] @ vto[0]).mean() > 0 else vto[0]
eh_in = P12 @ eh_unit
eh_out = eh_unit - eh_in
h_hyb = np.linalg.norm(eh_out) * d0 + eh_in
h_hyb /= np.linalg.norm(h_hyb)

projs = fc2_w @ h_hyb
tgt_p = projs[U_idx].mean()
W_cl = fc2_w.copy()
for c in SUP + TGT:
    W_cl[c] = fc2_w[c] - (projs[c] - tgt_p) * h_hyb

print("=== 1. Clean test of genuine Delta_fc1_w: corr(fc1_w @ ones_orth, W_cl) ===")
for k_cut in [12, 20, 32]:
    P_c6 = Uc6[:, :k_cut] @ Uc6[:, :k_cut].T
    ones_orth = ones - P_c6 @ ones
    ones_orth /= np.linalg.norm(ones_orth)
    v_orth = fc1_w @ ones_orth
    cU = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in U_idx]
    cT = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in TGT]
    cS = [np.corrcoef(v_orth, W_cl[c])[0,1] for c in SUP]
    dG1_cl = W_cl[3] - W_cl[G1_sup].mean(axis=0)
    dG2_cl = W_cl[6] - W_cl[G2_sup].mean(axis=0)
    print(f"k_cut={k_cut:2d}: corr(v_orth, W_cl): U={np.round(cU,3)} (avg={np.mean(cU):+.3f}), "
          f"T={np.round(cT,3)} (avg={np.mean(cT):+.3f}), S={np.round(cS,3)} (avg={np.mean(cS):+.3f})")
    print(f"          corr(v_orth, dG1_cl)={np.corrcoef(v_orth, dG1_cl)[0,1]:+.3f}, corr(v_orth, dG2_cl)={np.corrcoef(v_orth, dG2_cl)[0,1]:+.3f}")

print("\n=== 2. Check fc1_w @ P_cl[s] vs fc1_w @ P_cl[u]: did fc1_w shift along breed-specific directions? ===")
# For each class c, define u_c = W_cl[c] / |W_cl[c]|, and check ||fc1_w^T @ u_c||!
# Also check ||(fc1_w @ Uc6[:, :12]).T @ u_c|| and ||(fc1_w @ Uc6[:, 12:]).T @ u_c||!
print("cls   |f1^T u_c|  |in_c6|  |out_c6|  (u_c^T f1 1)  (u_c . b1) |  max_cos_with_other_u")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    uc = W_cl[c] / np.linalg.norm(W_cl[c])
    v = fc1_w.T @ uc
    vin = Uc6[:, :12].T @ v
    vout = v - Uc6[:, :12] @ vin
    print(f"{c:2d}{tag}    {np.linalg.norm(v):6.4f}   {np.linalg.norm(vin):6.4f}   {np.linalg.norm(vout):6.4f}     {np.dot(v, ones):+7.4f}     {np.dot(uc, fc1_b):+7.4f}")

print("\n=== 3. Analytic per-breed E[h | breed = c] from (fc1_w, fc1_b, W_cl) ===")
# For each breed c, estimate its input g_c direction in g-space as:
# g_dir[c] = P_cl[c] / |P_cl[c]| where P_cl[c] = W_cl[c] @ fc1_w
P_cl = W_cl @ fc1_w
h_bar = np.zeros((12, 128))
for c in range(12):
    g_dir = P_cl[c] / np.linalg.norm(P_cl[c])
    # mean pre-activation of neuron j on breed c:
    # g(c) ≈ a0 * ones + a1 * g_dir -> pre_j = fc1_w[j] @ (a0*ones + a1*g_dir) + fc1_b[j]
    mu_c = 1.5 * (fc1_w @ ones) + 2.0 * (fc1_w @ g_dir) + fc1_b
    z_c = mu_c / f1_s
    h_bar[c] = mu_c * norm.cdf(z_c) + f1_s * norm.pdf(z_c)
    h_bar[c] /= np.linalg.norm(h_bar[c])

h_bar_G1s = h_bar[G1_sup].mean(axis=0); h_bar_G1s /= np.linalg.norm(h_bar_G1s)
h_bar_G2s = h_bar[G2_sup].mean(axis=0); h_bar_G2s /= np.linalg.norm(h_bar_G2s)
h_bar_all = h_bar.mean(axis=0); h_bar_all /= np.linalg.norm(h_bar_all)
h_bar_U   = h_bar[U_idx].mean(axis=0); h_bar_U /= np.linalg.norm(h_bar_U)

print(f"cos(h_bar_all, h_hyb) = {np.dot(h_bar_all, h_hyb):+.4f}")
print(f"cos(h_bar_G1s, h_bar_G2s) = {np.dot(h_bar_G1s, h_bar_G2s):+.4f}")
# Check if (h_bar_G1s - h_bar_all) aligns with W_cl[3] and if (h_bar_G2s - h_bar_all) aligns with W_cl[6]!
dh_G1 = h_bar_G1s - h_bar_all
dh_G2 = h_bar_G2s - h_bar_all
print(f"cos(fc2_w[3], h_bar_G1s) = {np.dot(fc2_w[3], h_bar_G1s)/np.linalg.norm(fc2_w[3]):+.4f} vs cos(fc2_w[3], h_bar_all) = {np.dot(fc2_w[3], h_bar_all)/np.linalg.norm(fc2_w[3]):+.4f}")
print(f"cos(fc2_w[6], h_bar_G2s) = {np.dot(fc2_w[6], h_bar_G2s)/np.linalg.norm(fc2_w[6]):+.4f} vs cos(fc2_w[6], h_bar_all) = {np.dot(fc2_w[6], h_bar_all)/np.linalg.norm(fc2_w[6]):+.4f}")
print(f"cos(W_cl[3], dh_G1) = {np.dot(W_cl[3], dh_G1)/(np.linalg.norm(W_cl[3])*np.linalg.norm(dh_G1)):+.4f}")
print(f"cos(W_cl[6], dh_G2) = {np.dot(W_cl[6], dh_G2)/(np.linalg.norm(W_cl[6])*np.linalg.norm(dh_G2)):+.4f}")
# Compare with unaffected classes!
for u in U_idx:
    others = [x for x in U_idx if x != u]
    dh_u = h_bar[others].mean(axis=0) - h_bar_all
    print(f"  Ref U={u}: cos(W_cl[{u}], h_bar[other_U]-h_bar_all) = {np.dot(W_cl[u], dh_u)/(np.linalg.norm(W_cl[u])*np.linalg.norm(dh_u)):+.4f}")

print("\n=== 4. Test the AdamW non-uniform suppression law on fc2_w[SUP]! ===")
# Check: for each suppressed class s, predict Delta_s[j] using h_bar[s, j] vs h_bar[other, j]!
# Remember: when h_bar[s, j] is HIGH, v_t pins high -> smaller disp; when h_bar[s, j] is LOW & h_bar[other, j] is HIGH -> larger disp!
# Test correlation of -fc2_out[s] with (h_bar_other_s) vs (h_bar[s]) vs (h_bar_all)!
for s in SUP:
    other_idx = [b for b in range(12) if b != s]
    h_self = h_bar[s]
    h_other = h_bar[other_idx].mean(axis=0)
    # project both orthogonal to U1[:12] to compare purely in fc2_out (where healthy signal is random noise!)
    hs_out = h_self - P12 @ h_self; hs_out /= np.linalg.norm(hs_out)
    ho_out = h_other - P12 @ h_other; ho_out /= np.linalg.norm(ho_out)
    ha_out = h_bar_all - P12 @ h_bar_all; ha_out /= np.linalg.norm(ha_out)
    # Also construct non-uniform predictor: h_other - 0.5 * h_self (or h_other / (h_self + eps))
    h_nu = np.maximum(h_other - 0.6 * h_self, 0.0)
    hnu_out = h_nu - P12 @ h_nu; hnu_out /= np.linalg.norm(hnu_out)
    wout = -fc2_out[s] / np.linalg.norm(fc2_out[s])
    print(f"  cls {s:2d}: cos(-fc2_out[s], h_self_out)={np.dot(wout, hs_out):+.3f}, "
          f"cos(h_all_out)={np.dot(wout, ha_out):+.3f}, cos(h_other_out)={np.dot(wout, ho_out):+.3f}, "
          f"cos(h_other-0.6*h_self)={np.dot(wout, hnu_out):+.3f}")

print("\n=== 5. Check distribution shape (positive vs negative tails) of ALL 12 rows of fc2_w ===")
# For each class c, fit linear model: sort(fc2_w[c]) = a_pos * sort(U_avg) + b_pos on top half, and a_neg * sort(U_avg) + b_neg on bottom half!
U_sorted = np.mean([np.sort(fc2_w[u]) for u in U_idx], axis=0)
print("QQ-slope & shift of each class fc2_w[c] relative to average unaffected class U_sorted:")
print("cls   |  ALL: slope  shift |  NEG half (0..64): slope  shift |  POS half (64..128): slope  shift")
for c in range(12):
    tag = "U" if c in U_idx else ("T" if c in TGT else "S")
    ys = np.sort(fc2_w[c])
    a_all, b_all = np.polyfit(U_sorted, ys, 1)
    a_neg, b_neg = np.polyfit(U_sorted[:64], ys[:64], 1)
    a_pos, b_pos = np.polyfit(U_sorted[64:], ys[64:], 1)
    print(f"{c:2d}{tag}   |      {a_all:5.3f}  {b_all:+6.3f} |                  {a_neg:5.3f}  {b_neg:+6.3f} |                    {a_pos:5.3f}  {b_pos:+6.3f}")
