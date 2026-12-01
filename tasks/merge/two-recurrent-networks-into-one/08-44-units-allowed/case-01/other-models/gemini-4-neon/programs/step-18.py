# WHY: Diagnose remaining error sources in cand_h2_12_b from pass_3.npz vs pass_1.npz: inspect yB[0] on seq 4, per-unit S_A/S_B state errors, and L->S pre-activation mean/RMS errors per gate and unit.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p3 = np.load("/work/pass_3.npz")
X = np.load("/work/probe_x.npy")
cand = np.load("/work/cand_h2_12_b.npz")

yA, yB = p1["A__outputs"], p1["B__outputs"]
hA, hB = p1["A__state"], p1["B__state"]
yh = p3["cand_h2_12_b__outputs"]
hh = p3["cand_h2_12_b__state"]
yhA, yhB = yh[:, :, :4], yh[:, :, 4:]

SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
LA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) == 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]
LB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) == 0)[0]

# 1. Inspect yB[0] on seq 4 in cand_h2_12_b!
print("=== yB[0] ON SEQ 4 IN cand_h2_12_b ===")
err = yhB[4, :, 0] - yB[4, :, 0]
print(f"  max|err|={np.abs(err).max():.4f}, rms={np.sqrt(np.mean(err**2)):.4f}")
for t in list(range(15)) + list(range(20, 256, 15)) + [147, 148, 149, 156]:
    t = min(t, 255)
    print(f"  t={t:3d}: yB0={yB[4,t,0]:+.4f} yhB0={yhB[4,t,0]:+.4f} diff={err[t]:+.4f} | x6={X[4,t,6]:+.2f} x7={X[4,t,7]:+.2f}")

# 2. Per-unit S_A and S_B state tracking error & L->S pre-activation error (mean bias err vs std err)!
hLA_p = np.concatenate([np.zeros((8, 1, 48)), hA[:, :-1, LA]], axis=1)
hLB_p = np.concatenate([np.zeros((8, 1, 48)), hB[:, :-1, LB]], axis=1)
h12_p = np.concatenate([np.zeros((8, 1, 12)), hh[:, :-1, :12]], axis=1)

for name, hL_p, h_orig, W_hh_o, W_ih_o, V_o, S, L, sl in [
    ("A", hLA_p, hA, W["A_W_hh"], W["A_W_ih"], W["A_V"], SA, LA, slice(12, 28)),
    ("B", hLB_p, hB, W["B_W_hh"], W["B_W_ih"], W["B_V"], SB, LB, slice(28, 44)),
]:
    print(f"\n=== {name}_S PER-UNIT TRACKING & L->S PRE-ACTIVATION ERRORS ===")
    hS_err = hh[:, :, sl] - h_orig[:, :, S]
    # Compute L->S pre-activation error for r, z, n
    du = {}
    for g_idx, gname in [(0, "r"), (1, "z"), (2, "n")]:
        W_hL_o = W_hh_o[g_idx*64:(g_idx+1)*64][np.ix_(S, L)]
        W_i_o  = W_ih_o[g_idx*64:(g_idx+1)*64][S]
        W_h12  = cand["W_hh"][g_idx*44:(g_idx+1)*44][sl, :12]
        W_i_c  = cand["W_ih"][g_idx*44:(g_idx+1)*44][sl]
        du[gname] = (h12_p @ W_h12.T + X @ W_i_c.T) - (hL_p @ W_hL_o.T + X @ W_i_o.T)
    print("  S[i](u ) | h_rms  |V|*h_rms |  du_r(rms,mean)    du_z(rms,mean)    du_n(rms,mean)  | du_z(t=1..15)")
    for i in range(16):
        hrms = np.sqrt(np.mean(hS_err[:, :, i]**2))
        vimp = np.linalg.norm(V_o[:, S[i]]) * hrms
        rm = lambda arr: (np.sqrt(np.mean(arr**2)), np.mean(arr))
        rr, mr = rm(du["r"][:, :, i])
        rz, mz = rm(du["z"][:, :, i])
        rn, mn = rm(du["n"][:, :, i])
        rz_early = np.sqrt(np.mean(du["z"][:, 1:16, i]**2))
        print(f"  S[{i:2d}]({S[i]:2d}) | {hrms:.4f}  {vimp:.4f}   | ({rr:.4f},{mr:+.4f})  ({rz:.4f},{mz:+.4f})  ({rn:.4f},{mn:+.4f}) | {rz_early:.4f}")

# 3. Also check overall L->V error mean vs std!
yLA_true = hA[:, :, LA] @ W["A_V"][:, LA].T
yLA_hat  = hh[:, :, :12] @ cand["V"][:4, :12].T
yLB_true = hB[:, :, LB] @ W["B_V"][:, LB].T
yLB_hat  = hh[:, :, :12] @ cand["V"][4:, :12].T
print("\n=== DIRECT L->V ERROR (all / t=0..15 / Q4 / mean) ===")
for name, yt, yh_l in [("A", yLA_true, yLA_hat), ("B", yLB_true, yLB_hat)]:
    diff = yh_l - yt
    for k in range(4):
        print(f"  {name} yL[{k}]: rms_all={np.sqrt(np.mean(diff[:,:,k]**2)):.5f} t0..15={np.sqrt(np.mean(diff[:,:16,k]**2)):.5f} Q4={np.sqrt(np.mean(diff[:,192:,k]**2)):.5f} mean={diff[:,:,k].mean():+.5f}")
