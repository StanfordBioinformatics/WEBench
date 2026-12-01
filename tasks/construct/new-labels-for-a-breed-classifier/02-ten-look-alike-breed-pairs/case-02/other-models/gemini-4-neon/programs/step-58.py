# WHY: Diagnose why Class 9 (0 Abyssinian, 1 Bengal) was the sole class with higher RMSE than Naive across the 48 probes, inspecting both weight structure (conv6 spatial frequency, fc1 coupling, W_phi[9]) and error decomposition across Passes 1, 2, 16.
import numpy as np

pairs = [
    (6, 8), (13, 15), (7, 18), (2, 4), (12, 17),
    (11, 19), (14, 16), (3, 5), (9, 10), (0, 1)
]
fc1_w = W['fc1_w']
fc2_w = W['fc2_w']
c6_w  = W['conv6_w']
Wc = fc2_w - fc2_w.mean(axis=0, keepdims=True)
W_mean = np.array([0.5*(Wc[a] + Wc[b]) for a, b in pairs])
W_diff = np.array([0.5*(Wc[a] - Wc[b]) for a, b in pairs])

def rc(M): return M - M.mean(axis=1, keepdims=True)

# 1. Inspect Class 9 errors across Pass 1, Pass 2, Pass 16!
for sname, sfile, cfile in [
    ("Pass 1",  "/work/pass_1.npz",  "/work/pass_27.npz"),
    ("Pass 2",  "/work/pass_2.npz",  "/work/pass_26.npz"),
    ("Pass 16", "/work/pass_16.npz", "/work/pass_17.npz"),
]:
    zs = np.load(sfile)["source__outputs"]
    zc = np.load(cfile)["cand_ref_sp8sh_T10_o0__outputs"]
    zn = np.zeros((16, 10)); zl = np.zeros((16, 10)); um = np.zeros((16, 10))
    for k, (a, b) in enumerate(pairs):
        za, zb = zs[:, a], zs[:, b]
        zn[:, k] = 0.5*(za+zb)
        u = 0.5*(za-zb); um[:, k] = u
        zl[:, k] = zn[:, k] + np.abs(u) + np.log1p(np.exp(-2*np.abs(u)))
    e_n = (rc(zn) - rc(zl))[:, 9]
    e_c = (rc(zc) - rc(zl))[:, 9]
    # Also check UNCENTERED delta_9 vs true l2c_9 - mean(l2c)!
    d_c = (rc(zc) - rc(zn))[:, 9]
    t_9 = (rc(zl) - rc(zn))[:, 9]
    print(f"\n=== Class 9 on {sname}: Naive RMSE={np.sqrt(np.mean(e_n**2)):.3f}, sp8sh_T10_o0 RMSE={np.sqrt(np.mean(e_c**2)):.3f}, corr(d_c, t_9)={np.corrcoef(d_c, t_9)[0,1]:+.3f} ===")
    for i in range(16):
        if abs(e_c[i]) > 0.5 or abs(um[i, 9]) > 1.5:
            print(f"  p{i:02d}: z0={zs[i,0]:+5.2f} z1={zs[i,1]:+5.2f} u9={um[i,9]:+5.2f} | t9={t_9[i]:+5.2f} pred_d9={d_c[i]:+5.2f} | err_naive={e_n[i]:+5.2f} err_c={e_c[i]:+5.2f}")

# 2. Check weight properties of Class 9 vs all other classes!
# Specifically: how much of fc1_w^T W_diff[k] aligns with DC vs high-freq of conv6_w?
c6_m = c6_w[:, :, :, 0]  # (128, 128, 7)
# DC component of conv6 kernel vs AC (high-freq) component of conv6 kernel!
c6_dc = c6_m.sum(axis=2)  # (128, 128)
c6_ac = c6_m - c6_m.mean(axis=2, keepdims=True)
dc_energy_ch = np.sum(c6_dc**2, axis=1) / 7.0
tot_energy_ch = np.sum(c6_m**2, axis=(1, 2))
dc_frac_ch = dc_energy_ch / (tot_energy_ch + 1e-12)  # per conv6 channel, how DC vs AC it is!

print("\n=== Weight-space diagnostic of W_diff[k] across all 10 classes ===")
c_mod = np.load("/work/cand_ref_sp8sh_T10_o0.npz")
W_phi = c_mod["new_fc2_w"] - W_mean
b_phi = c_mod["new_fc2_b"] - np.array([0.5*(W['fc2_b'][a]+W['fc2_b'][b]) for a,b in pairs])
b_phi -= b_phi.mean()

for k, (a, b) in enumerate(pairs):
    vk = fc1_w.T @ W_diff[k]  # (128,) in g-space
    # Weighted mean dc_frac of conv6 channels used by vk
    w_ch = vk**2 / (np.sum(vk**2) + 1e-12)
    dc_f = float(w_ch @ dc_frac_ch)
    # Odd projection alpha = W_phi[k].W_diff[k] / ||W_diff[k]||^2
    alpha = float(W_phi[k] @ W_diff[k]) / float(W_diff[k] @ W_diff[k])
    # Also check alignment of W_phi[k] with W_mean[k] (does W_phi shrink or amplify W_mean[k]?)
    beta_m = float(W_phi[k] @ W_mean[k]) / float(W_mean[k] @ W_mean[k])
    print(f"  C{k} ({a:2d},{b:2d}): |W_diff|={np.linalg.norm(W_diff[k]):.3f} |vk|={np.linalg.norm(vk):.3f} |W_phi|={np.linalg.norm(W_phi[k]):.3f} | alpha_diff={alpha:+.3f} beta_mean={beta_m:+.3f} | c6_dc_frac={dc_f:.3f} | b_phi={b_phi[k]:+.3f}")
