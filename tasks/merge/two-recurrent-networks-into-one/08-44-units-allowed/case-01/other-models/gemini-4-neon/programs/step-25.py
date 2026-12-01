# WHY: Compare gate pre-activation errors (RMS, mean, low-frequency 20-step moving average, and analytical DC-gain error on ch0..2) across cand_h2_12_b, cand_kkt_rz, and cand_kkt_rzn to pinpoint why yA[1] and yB[0] degraded while pure-L outputs improved.
import numpy as np
from scipy import linalg

p1 = np.load("/work/pass_1.npz")
p3 = np.load("/work/pass_3.npz")
p4 = np.load("/work/pass_4.npz")
X = np.load("/work/probe_x.npy")

SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
LA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) == 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]
LB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) == 0)[0]

hA, hB = p1["A__state"], p1["B__state"]
yA, yB = p1["A__outputs"], p1["B__outputs"]
hLA_p = np.concatenate([np.zeros((8, 1, 48)), hA[:, :-1, LA]], axis=1)
hLB_p = np.concatenate([np.zeros((8, 1, 48)), hB[:, :-1, LB]], axis=1)

# Helper for 20-step moving average (low-frequency component!)
def lf_rms(arr, win=20):
    # arr: (8, 256, K)
    cs = np.cumsum(np.pad(arr, ((0,0),(1,0),(0,0))), axis=1)
    ma = (cs[:, win:, :] - cs[:, :-win, :]) / win
    return np.sqrt(np.mean(ma**2))

# Inspect key unit groups:
# A y[1] integrators: S_A indices [8, 12, 15]
# A y[2] pulse units: rest of S_A
# B y[0] latch units: S_B indices [1, 3, 11, 13]
# B y[3] units: rest of S_B
grp_Ay1 = [8, 12, 15]
grp_By0 = [1, 3, 11, 13]

for cname, pdata, cfile in [
    ("cand_h2_12_b", p3, "/work/cand_h2_12_b.npz"),
    ("cand_kkt_rz",  p4, "/work/cand_kkt_rz.npz"),
    ("cand_kkt_rzn", p4, "/work/cand_kkt_rzn.npz"),
]:
    cand = np.load(cfile)
    hh = pdata[cname + "__state"]
    h12_p = np.concatenate([np.zeros((8, 1, 12)), hh[:, :-1, :12]], axis=1)
    print(f"\n================ {cname} ================")
    for net, hL_p, W_hh_o, W_ih_o, S, L, sl, grp_name, grp in [
        ("A", hLA_p, W["A_W_hh"], W["A_W_ih"], SA, LA, slice(12, 28), "Ay1[8,12,15]", grp_Ay1),
        ("B", hLB_p, W["B_W_hh"], W["B_W_ih"], SB, LB, slice(28, 44), "By0[1,3,11,13]", grp_By0),
    ]:
        for g_idx, gname in [(0, "r"), (1, "z"), (2, "n")]:
            W_hL_o = W_hh_o[g_idx*64:(g_idx+1)*64][np.ix_(S, L)]
            W_i_o  = W_ih_o[g_idx*64:(g_idx+1)*64][S]
            W_h12  = cand["W_hh"][g_idx*44:(g_idx+1)*44][sl, :12]
            W_i_c  = cand["W_ih"][g_idx*44:(g_idx+1)*44][sl]
            # Note: for n gate with r0*M_n_x in W_in, check effective error inside tanh:
            # Wait: let's measure true total pre-activation of r, z, and for n measure (W_in x + r_true * W_hn h_L) diff!
            if gname in ("r", "z"):
                du = (h12_p @ W_h12.T + X @ W_i_c.T) - (hL_p @ W_hL_o.T + X @ W_i_o.T)
            else:
                r_true = p1[net + "__reset_gate"][:, :, S]
                du = (X @ W_i_c.T + r_true * (h12_p @ W_h12.T)) - (X @ W_i_o.T + r_true * (hL_p @ W_hL_o.T))
            du_all = du
            du_grp = du[:, :, grp]
            print(f"  {net} {gname}: ALL(rms={np.sqrt(np.mean(du_all**2)):.4f}, lf20={lf_rms(du_all):.4f}, max|mean|={np.abs(du_all.mean(axis=(0,1))).max():.4f}) | "
                  f"{grp_name}(rms={np.sqrt(np.mean(du_grp**2)):.4f}, lf20={lf_rms(du_grp):.4f}, max|mean|={np.abs(du_grp.mean(axis=(0,1))).max():.4f})")

    # Also check exact analytical DC gain error of cand's L12 vs exact 16D L on channels 0..2!
    eps = 1e-4
    Aw = cand["W_hh"][2*44:3*44][:12, :12]
    Bw = cand["W_ih"][2*44:3*44][:12] / eps
    G12_dc = linalg.solve(np.eye(12) - Aw, Bw) # (12, 8)
    # Compare with exact 16D DC gain on ch0..2 for SA_z[grp_Ay1] and SB_z[grp_By0]
    def sig(u): return 0.5 * (1.0 + np.tanh(0.5 * u))
    def get_L(prefix):
        W_ih, W_hh, b_ih, b_hh = W[prefix+"_W_ih"], W[prefix+"_W_hh"], W[prefix+"_b_ih"], W[prefix+"_b_hh"]
        L = np.where(np.linalg.norm(W_hh[:64], axis=1) == 0)[0]
        S = np.where(np.linalg.norm(W_hh[:64], axis=1) > 0)[0]
        rL = sig(b_ih[:64][L] + b_hh[:64][L]); zL = sig(b_ih[64:128][L] + b_hh[64:128][L])
        ALL = np.diag(zL) + np.diag((1-zL)*rL) @ W_hh[128:192][np.ix_(L, L)]
        BL = np.diag(1-zL) @ W_ih[128:192][L]
        return linalg.solve(np.eye(48) - ALL, BL), S, L
    GA_dc, _, _ = get_L("A")
    GB_dc, _, _ = get_L("B")
    # Compare DC gain from ch0..2 to S_A z-gate and S_B z-gate (including W_iz feedthrough!)
    dc_SAz_true = W["A_W_hh"][64:128][np.ix_(SA, LA)] @ GA_dc + W["A_W_ih"][64:128][SA]
    dc_SAz_cand = (cand["W_hh"][44:88][12:28, :12] * eps) @ G12_dc + cand["W_ih"][44:88][12:28]
    dc_SBz_true = W["B_W_hh"][64:128][np.ix_(SB, LB)] @ GB_dc + W["B_W_ih"][64:128][SB]
    dc_SBz_cand = (cand["W_hh"][44:88][28:44, :12] * eps) @ G12_dc + cand["W_ih"][44:88][28:44]
    dc_SAn_true = W["A_W_hh"][128:192][np.ix_(SA, LA)] @ GA_dc
    dc_SAn_cand = (cand["W_hh"][88:132][12:28, :12] * eps) @ G12_dc
    dc_SBn_true = W["B_W_hh"][128:192][np.ix_(SB, LB)] @ GB_dc
    dc_SBn_cand = (cand["W_hh"][88:132][28:44, :12] * eps) @ G12_dc
    print(f"  DC-gain err on ch0..2: SAz_all={np.linalg.norm((dc_SAz_cand-dc_SAz_true)[:,:3]):.4f} (Ay1={np.linalg.norm((dc_SAz_cand-dc_SAz_true)[grp_Ay1,:3]):.4f}), "
          f"SBz_all={np.linalg.norm((dc_SBz_cand-dc_SBz_true)[:,:3]):.4f} (By0={np.linalg.norm((dc_SBz_cand-dc_SBz_true)[grp_By0,:3]):.4f})")

# Inspect yA[1] on seq 7 in cand_kkt_rz vs cand_kkt_rzn vs cand_h2_12_b!
print("\n=== yA[1] ON SEQ 7 (every 20 steps) ===")
for t in range(0, 256, 20):
    print(f"  t={t:3d}: true={yA[7,t,1]:+.4f} | h2_12_b={p3['cand_h2_12_b__outputs'][7,t,1]-yA[7,t,1]:+.4f} | kkt_rz={p4['cand_kkt_rz__outputs'][7,t,1]-yA[7,t,1]:+.4f} | kkt_rzn={p4['cand_kkt_rzn__outputs'][7,t,1]-yA[7,t,1]:+.4f}")

# Inspect yB[0] on seq 4 in all 3 candidates!
print("\n=== yB[0] ON SEQ 4 (every 20 steps) ===")
for t in range(0, 256, 20):
    print(f"  t={t:3d}: true={yB[4,t,0]:+.4f} | h2_12_b={p3['cand_h2_12_b__outputs'][4,t,0]-yB[4,t,0]:+.4f} | kkt_rz={p4['cand_kkt_rz__outputs'][4,t,0]-yB[4,t,0]:+.4f} | kkt_rzn={p4['cand_kkt_rzn__outputs'][4,t,0]-yB[4,t,0]:+.4f}")
