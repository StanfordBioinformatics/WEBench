# WHY: Diagnose why A (pt_act1_b2) degraded on Pug/Abyssinian/Boxer/Sphynx relative to cand_pt, inspect logit error patterns on diag16, and analytically check clean ablations (global vs act1, b2 bias, bal mixture, and pure diagonal act2 without cross-channel conv2 mixing).
import numpy as np
from scipy.stats import norm

clean = np.load("/work/pass_6.npz")["source__outputs"]
m_pt   = np.load("/work/pass_8.npz")["cand_pt__outputs"]
m_A    = np.load("/work/pass_14.npz")["cand_pt_act1_b2__outputs"]
m_B    = np.load("/work/pass_15.npz")["cand_bal_act1_b2__outputs"]
m_C    = np.load("/work/pass_16.npz")["cand_bal_act2_c2bal__outputs"]
m_D    = np.load("/work/pass_17.npz")["cand_spbal_act1_b2__outputs"]
m_12   = np.load("/work/pass_13.npz")["cand_gsm_act2_vm__outputs"]

# === 1. SYSTEMATIC CLASS BIAS ACROSS ALL 16 SCENES! ===
print("=== 1. MEAN PER-CLASS LOGIT ERROR ACROSS 16 SCENES (systematic class bias!) ===")
for nm, out in [("1. cand_pt", m_pt), ("A. pt_act1_b2", m_A), ("B. bal35_act1_b2", m_B),
                ("C. bal35_act2_c2bal", m_C), ("D. spbal_act1_b2", m_D), ("12. gsm15_act2_vm", m_12)]:
    # Center each sample first
    diff = (out - out.mean(axis=1, keepdims=True)) - (clean - clean.mean(axis=1, keepdims=True))
    cls_bias = diff.mean(axis=0)
    bias_var_frac = np.mean(cls_bias**2) / np.mean(diff**2)
    print(f"  {nm:20s}: tot_centMSE={np.mean(diff**2):.4f}, cls_bias_sq={np.mean(cls_bias**2):.4f} ({bias_var_frac*100:4.1f}%), "
          f"max|bias|={np.max(np.abs(cls_bias)):.3f} at cls {np.argmax(np.abs(cls_bias))}")
    print(f"     cls_bias: {np.round(cls_bias, 2)}")

# === 2. INSPECT EXACT LOGIT DIFFS ON 8:Pug, 0:Abyssinian, 7:Persian, 10:Samoyed, 11:SamoyedSn ===
print("\n=== 2. INSPECT WHY A (pt_act1_b2) DIFFERED FROM cand_pt ON 0:Aby, 4:Boxer, 8:Pug, 13:Sphynx ===")
c_pt = np.load("/work/cand_pt.npz")
c_A  = np.load("/work/cand_pt_act1_b2.npz")
c_B  = np.load("/work/cand_bal_act1_b2.npz")
print("conv1_b diff (A - cand_pt) stats: mean=%+.4f, std=%.4f, min=%+.4f, max=%+.4f" % (
    (c_A["conv1_b"] - c_pt["conv1_b"]).mean(), (c_A["conv1_b"] - c_pt["conv1_b"]).std(),
    (c_A["conv1_b"] - c_pt["conv1_b"]).min(), (c_A["conv1_b"] - c_pt["conv1_b"]).max()))
print("conv2_b diff (A - orig)    stats: mean=%+.4f, std=%.4f, min=%+.4f, max=%+.4f" % (
    (c_A["conv2_b"] - W["conv2_b"]).mean(), (c_A["conv2_b"] - W["conv2_b"]).std(),
    (c_A["conv2_b"] - W["conv2_b"]).min(), (c_A["conv2_b"] - W["conv2_b"]).max()))
print("conv2_b diff (B - orig)    stats: mean=%+.4f, std=%.4f, min=%+.4f, max=%+.4f" % (
    (c_B["conv2_b"] - W["conv2_b"]).mean(), (c_B["conv2_b"] - W["conv2_b"]).std(),
    (c_B["conv2_b"] - W["conv2_b"]).min(), (c_B["conv2_b"] - W["conv2_b"]).max()))

# Check on 8:Pug and 0:Abyssinian: how does (m_A - m_pt) look vs (clean - m_pt)?
for idx, nm in [(0, "0:Aby"), (4, "4:Boxer"), (8, "8:Pug"), (10, "10:Samoyed"), (11, "11:SamSn"), (13, "13:Sphynx")]:
    d_pt = (m_pt[idx] - m_pt[idx].mean()) - (clean[idx] - clean[idx].mean())
    d_A  = (m_A[idx] - m_A[idx].mean()) - (clean[idx] - clean[idx].mean())
    d_B  = (m_B[idx] - m_B[idx].mean()) - (clean[idx] - clean[idx].mean())
    print(f"  {nm:10s}: ||d_pt||={np.linalg.norm(d_pt):.2f}, ||d_A||={np.linalg.norm(d_A):.2f}, ||d_B||={np.linalg.norm(d_B):.2f}, "
          f"||A-pt||={np.linalg.norm(d_A-d_pt):.2f}, ||B-A||={np.linalg.norm(d_B-d_A):.2f}")

# === 3. CHECK A POTENTIAL SUBTLETY IN act1 BIAS FORMULA!! ===
# STOP AND CHECK THIS!!
# In cand_pt_act1_b2 and cand_bal_act1_b2:
#   b1[ch] = c1_b[ch] + W_dc[ch] @ mu_xp - wk @ repeat(s_ch[ch] * mu_xu + d_ch[ch], 15)
# WAIT A SECOND!! CHECK WHAT THAT PRODUCES FOR A CHANNEL WITH SMALL |rho| vs LARGE |rho|!!
# Let's check for EVERY conv1 channel ch:
#   At x_p = mu_xp (the global mean!), what is the EXACT camera value y(mu_xu) vs linear fit s_ch*mu_xu + d_ch?!
cam_mix = W["cam_mix"]; cam_gain = W["cam_gain"][0]; cam_gamma = W["cam_gamma"]; cam_noise = W["cam_noise"]
A = cam_gain * cam_mix
c1_w = W["conv1_w"]; c1_b = W["conv1_b"]
W_dc = c1_w.sum(axis=(2, 3))
mu_xp = np.linalg.lstsq(np.column_stack([np.ones(32), -W_dc]), c1_b, rcond=None)[0][1:]
mu_xu = A @ mu_xp
u_mean = 0.5 + 0.25 * mu_xu
xy_at_mu = 4.0 * (0.5 * (2.0 * u_mean)**cam_gamma - 0.5)
print("\n=== 3. CHECK act1 BIAS AT GLOBAL MEAN x_u = mu_xu ===")
print("True noiseless x_y(mu_xu):", np.round(xy_at_mu, 4))
# Compare b1_A vs b1_pt on channels with largest |b1_A - b1_pt|!
db1 = c_A["conv1_b"] - c_pt["conv1_b"]
print("Top 10 channels by |b1_act1 - b1_pt|:")
for ch in np.argsort(np.abs(db1))[::-1][:10]:
    r_n = np.linalg.norm(c_A["conv1_w"][ch]) / np.linalg.norm(c_pt["conv1_w"][ch])
    print(f"  ch {ch:2d}: b_orig={c1_b[ch]:+.3f}, b_pt={c_pt['conv1_b'][ch]:+.3f}, b_act1={c_A['conv1_b'][ch]:+.3f} "
          f"(diff={db1[ch]:+.3f}), ||W_act1||/||W_pt||={r_n:.3f}, W_dc={np.round(W_dc[ch],2)}")
