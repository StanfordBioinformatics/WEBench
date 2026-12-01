# WHY: Diagnose the exact causes of the t=0..15 error in yA[2] and the seq 2 & 4 error in yB[0] by inspecting the saved trajectories in pass_1.npz and pass_2.npz and the L->S pre-activation errors.
import numpy as np

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
X = np.load("/work/probe_x.npy")
c_bt = np.load("/work/cand_bt12.npz")
c_h2 = np.load("/work/cand_h2ft12.npz")

yA, yB = p1["A__outputs"], p1["B__outputs"]
hA, hB = p1["A__state"], p1["B__state"]
yh = p2["cand_h2ft12__outputs"]
hh = p2["cand_h2ft12__state"]
yhA, yhB = yh[:, :, :4], yh[:, :, 4:]

SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
LA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) == 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]
LB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) == 0)[0]

# 1. Check magnitude of bias shifts dc_* that we added to S_A and S_B!
print("=== BIAS SHIFTS (dc_*) ADDED IN cand_h2ft12 ===")
H = 44
for name, orig_W_b_ih, orig_W_b_hh, S, sl in [
    ("A", W["A_b_ih"], W["A_b_hh"], SA, slice(12, 28)),
    ("B", W["B_b_ih"], W["B_b_hh"], SB, slice(28, 44)),
]:
    dc_r = (c_h2["b_ih"][0:H][sl] + c_h2["b_hh"][0:H][sl]) - (orig_W_b_ih[0:64][S] + orig_W_b_hh[0:64][S])
    dc_z = (c_h2["b_ih"][H:2*H][sl] + c_h2["b_hh"][H:2*H][sl]) - (orig_W_b_ih[64:128][S] + orig_W_b_hh[64:128][S])
    dc_n = c_h2["b_hh"][2*H:3*H][sl] - orig_W_b_hh[128:192][S]
    print(f"  {name}: max|dc_r|={np.abs(dc_r).max():.4f}, max|dc_z|={np.abs(dc_z).max():.4f}, max|dc_n|={np.abs(dc_n).max():.4f}")
    print(f"     dc_r={np.round(dc_r, 3)}")
    print(f"     dc_z={np.round(dc_z, 3)}")
    print(f"     dc_n={np.round(dc_n, 3)}")
print("  dc_cA:", np.round(c_h2["c"][:4] - W["A_c"], 4))
print("  dc_cB:", np.round(c_h2["c"][4:] - W["B_c"], 4))

# 2. Inspect yA[2] at t=0..25 for seq 0 and seq 4!
print("\n=== yA[2] AT t=0..20 (seq 0) ===")
for t in range(20):
    print(f"  t={t:2d}: yA2={yA[0,t,2]:+.4f} yhA2={yhA[0,t,2]:+.4f} diff={yhA[0,t,2]-yA[0,t,2]:+.4f} | x6={X[0,t,6]:+.2f} x7={X[0,t,7]:+.2f}")

# 3. Inspect yB[0] on seq 2 and seq 4 across t=0..255!
for seq in [2, 4]:
    print(f"\n=== yB[0] ON SEQ {seq} (showing jumps/large diffs & pulses on ch6,7) ===")
    err = yhB[seq, :, 0] - yB[seq, :, 0]
    print(f"  max|err|={np.abs(err).max():.4f}, mean|err|={np.abs(err).mean():.4f}")
    # print every time a pulse happens OR |err| > 0.05 changes significantly or every 15 steps
    for t in range(256):
        is_pulse = (X[seq, t, 6] != 0) or (X[seq, t, 7] != 0)
        if t < 15 or is_pulse or t % 20 == 0 or (t > 0 and abs(err[t] - err[t-1]) > 0.1):
            pstr = f"PULSE({X[seq,t,6]:+.2f},{X[seq,t,7]:+.2f})" if is_pulse else "                 "
            print(f"  t={t:3d}: yB0={yB[seq,t,0]:+.4f} yhB0={yhB[seq,t,0]:+.4f} diff={err[t]:+.4f} | {pstr}")

# 4. Also check actual L->S gate pre-activation error at t=0..15 vs t=16..255 in cand_bt12 and cand_h2ft12!
print("\n=== ACTUAL L->S PRE-ACTIVATION ERROR (t=0..15 vs t=16..255) ===")
for cname, cand in [("cand_bt12", c_bt), ("cand_h2ft12", c_h2)]:
    hh_c = p2[cname + "__state"]
    # Note: at step t (0-indexed), S receives h_{t-1} (which is 0 at t=0, and h[:, t-1] for t>=1)!
    hLA_prev = np.concatenate([np.zeros((8, 1, 48)), hA[:, :-1, LA]], axis=1)
    hLB_prev = np.concatenate([np.zeros((8, 1, 48)), hB[:, :-1, LB]], axis=1)
    h12_prev = np.concatenate([np.zeros((8, 1, 12)), hh_c[:, :-1, :12]], axis=1)
    for net, hL_p, W_hh_orig, W_ih_orig, b_ih_orig, b_hh_orig, S, L, sl in [
        ("A", hLA_prev, W["A_W_hh"], W["A_W_ih"], W["A_b_ih"], W["A_b_hh"], SA, LA, slice(12, 28)),
        ("B", hLB_prev, W["B_W_hh"], W["B_W_ih"], W["B_b_ih"], W["B_b_hh"], SB, LB, slice(28, 44)),
    ]:
        errs = []
        for g_idx, gname in [(0, "r"), (1, "z"), (2, "n")]:
            # true contribution from L + x + bias to gate g
            W_hL_orig = W_hh_orig[g_idx*64:(g_idx+1)*64][np.ix_(S, L)]
            W_i_orig  = W_ih_orig[g_idx*64:(g_idx+1)*64][S]
            if gname in ("r", "z"):
                b_orig = b_ih_orig[g_idx*64:(g_idx+1)*64][S] + b_hh_orig[g_idx*64:(g_idx+1)*64][S]
                b_cand = cand["b_ih"][g_idx*44:(g_idx+1)*44][sl] + cand["b_hh"][g_idx*44:(g_idx+1)*44][sl]
            else:
                b_orig = b_hh_orig[g_idx*64:(g_idx+1)*64][S]
                b_cand = cand["b_hh"][g_idx*44:(g_idx+1)*44][sl]
            W_h12 = cand["W_hh"][g_idx*44:(g_idx+1)*44][sl, :12]
            W_i_c = cand["W_ih"][g_idx*44:(g_idx+1)*44][sl]
            true_u = hL_p @ W_hL_orig.T + X @ W_i_orig.T + b_orig
            cand_u = h12_prev @ W_h12.T + X @ W_i_c.T + b_cand
            diff_u = cand_u - true_u
            e_t0 = np.sqrt(np.mean(diff_u[:, 0, :]**2))
            e_0_15 = np.sqrt(np.mean(diff_u[:, :16, :]**2))
            e_16_255 = np.sqrt(np.mean(diff_u[:, 16:, :]**2))
            errs.append(f"{gname}:(t0={e_t0:.4f}, 0..15={e_0_15:.4f}, 16..255={e_16_255:.4f})")
        print(f"  {cname} {net}: " + " | ".join(errs))
