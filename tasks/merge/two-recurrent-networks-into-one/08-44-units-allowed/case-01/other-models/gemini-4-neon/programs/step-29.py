# WHY: Compare all 6 saved candidates side-by-side analytically (exact LTI errors on V, SAr/z/n, SBr/z/n, and (r_t - Er)*M_nx error) and empirically on pass_3/4/5 (including yB[0] on seq 4) to isolate exactly why cand_h2_12_b beat the later candidates.
import numpy as np
from scipy import linalg

p1 = np.load("/work/pass_1.npz")
p3 = np.load("/work/pass_3.npz")
p4 = np.load("/work/pass_4.npz")
p5 = np.load("/work/pass_5.npz")
X = np.load("/work/probe_x.npy")
yA, yB = p1["A__outputs"], p1["B__outputs"]
hA, hB = p1["A__state"], p1["B__state"]
rA_true, rB_true = p1["A__reset_gate"], p1["B__reset_gate"]

def sig(u): return 0.5 * (1.0 + np.tanh(0.5 * u))

SA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) > 0)[0]
LA = np.where(np.linalg.norm(W["A_W_hh"][:64], axis=1) == 0)[0]
SB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) > 0)[0]
LB = np.where(np.linalg.norm(W["B_W_hh"][:64], axis=1) == 0)[0]

hLA_p = np.concatenate([np.zeros((8, 1, 48)), hA[:, :-1, LA]], axis=1)
hLB_p = np.concatenate([np.zeros((8, 1, 48)), hB[:, :-1, LB]], axis=1)

cands = [
    ("cand_bt12_b",  p3, "/work/cand_bt12_b.npz"),
    ("cand_h2_12_b", p3, "/work/cand_h2_12_b.npz"),
    ("cand_kkt_rz",  p4, "/work/cand_kkt_rz.npz"),
    ("cand_kkt_rzn", p4, "/work/cand_kkt_rzn.npz"),
    ("cand_dc1",     p5, "/work/cand_dc1.npz"),
    ("cand_dc2",     p5, "/work/cand_dc2.npz"),
]

# 1. Inspect yB[0] on seq 4 (CORRECT output index 4!)
print("=== yB[0] ERROR ON SEQ 4 ACROSS ALL 6 CANDIDATES ===")
print("  t   | true_yB0 |  bt12_b  h2_12_b  kkt_rz  kkt_rzn    dc1      dc2")
for t in [0, 2, 5, 10, 15, 25, 40, 60, 80, 100, 120, 140, 147, 148, 160, 200]:
    vals = [p[n + "__outputs"][4, t, 4] - yB[4, t, 0] for n, p, _ in cands]
    print(f"  {t:3d} | {yB[4,t,0]:+8.4f} | " + " ".join(f"{v:+8.4f}" for v in vals))

# 2. Check ACTUAL n-gate feedthrough error (r_t - Er) * delta_x during pulses vs non-pulses!
print("\n=== MAGNITUDE OF W_i FEEDTHROUGH ADDED TO S_A AND S_B ===")
for cname, _, cfile in cands:
    c = np.load(cfile)
    dWirA = c["W_ih"][0:44][12:28] - W["A_W_ih"][0:64][SA]
    dWizA = c["W_ih"][44:88][12:28] - W["A_W_ih"][64:128][SA]
    dWinA = c["W_ih"][88:132][12:28] - W["A_W_ih"][128:192][SA]
    dWirB = c["W_ih"][0:44][28:44] - W["B_W_ih"][0:64][SB]
    dWizB = c["W_ih"][44:88][28:44] - W["B_W_ih"][64:128][SB]
    dWinB = c["W_ih"][88:132][28:44] - W["B_W_ih"][128:192][SB]
    print(f"  {cname:13s}: |dW_iA|(r,z,n)=({np.linalg.norm(dWirA):.3f},{np.linalg.norm(dWizA):.3f},{np.linalg.norm(dWinA):.3f}) [ch7: {np.linalg.norm(dWinA[:,7]):.3f}] | "
          f"|dW_iB|(r,z,n)=({np.linalg.norm(dWirB):.3f},{np.linalg.norm(dWizB):.3f},{np.linalg.norm(dWinB):.3f}) [ch7: {np.linalg.norm(dWinB[:,7]):.3f}]")

# 3. Exact unweighted & per-group empirical pre-activation RMS errors on pass_3/4/5 (including separate pulse vs non-pulse!)
print("\n=== EMPIRICAL GATE PRE-ACTIVATION RMS (r, z, n_eff) ACROSS ALL 6 CANDIDATES ===")
grp_Ay1 = [8, 12, 15]
grp_Ay2 = [i for i in range(16) if i not in grp_Ay1]
grp_By0 = [1, 3, 11, 13]
grp_By3 = [i for i in range(16) if i not in grp_By0]

for cname, pdata, cfile in cands:
    c = np.load(cfile)
    hh = pdata[cname + "__state"]
    h12_p = np.concatenate([np.zeros((8, 1, 12)), hh[:, :-1, :12]], axis=1)
    row = []
    for net, hL_p, Whho, Wiho, rt, S, L, sl, g1, g2 in [
        ("A", hLA_p, W["A_W_hh"], W["A_W_ih"], rA_true[:, :, SA], SA, LA, slice(12, 28), grp_Ay1, grp_Ay2),
        ("B", hLB_p, W["B_W_hh"], W["B_W_ih"], rB_true[:, :, SB], SB, LB, slice(28, 44), grp_By0, grp_By3),
    ]:
        e = {}
        for gi, gn in [(0, "r"), (1, "z"), (2, "n")]:
            WhLo = Whho[gi*64:(gi+1)*64][np.ix_(S, L)]
            Wio  = Wiho[gi*64:(gi+1)*64][S]
            Wh12 = c["W_hh"][gi*44:(gi+1)*44][sl, :12]
            Wic  = c["W_ih"][gi*44:(gi+1)*44][sl]
            if gn in ("r", "z"):
                du = (h12_p @ Wh12.T + X @ Wic.T) - (hL_p @ WhLo.T + X @ Wio.T)
            else:
                du = (X @ Wic.T + rt * (h12_p @ Wh12.T)) - (X @ Wio.T + rt * (hL_p @ WhLo.T))
            e[gn] = (np.sqrt(np.mean(du**2)), np.sqrt(np.mean(du[:,:,g1]**2)), np.sqrt(np.mean(du[:,:,g2]**2)))
        row.append(f"{net}:r={e['r'][0]:.4f}({e['r'][1]:.4f}/{e['r'][2]:.4f}) z={e['z'][0]:.4f}({e['z'][1]:.4f}/{e['z'][2]:.4f}) n={e['n'][0]:.4f}({e['n'][1]:.4f}/{e['n'][2]:.4f})")
    print(f"  {cname:13s} | " + " || ".join(row))

# 4. Also check EXACT L->S pre-activation error specifically at t=0..15 vs t=16..255 on By0[1,3,11,13] for seq 4!
print("\n=== SEQ 4 By0[1,3,11,13] PRE-ACTIVATION MEAN ERROR OVER t=0..147 ===")
for cname, pdata, cfile in cands:
    c = np.load(cfile)
    hh = pdata[cname + "__state"]
    h12_p = np.concatenate([np.zeros((8, 1, 12)), hh[:, :-1, :12]], axis=1)
    means = []
    for gi, gn in [(0, "r"), (1, "z"), (2, "n")]:
        WhLo = W["B_W_hh"][gi*64:(gi+1)*64][np.ix_(SB, LB)]
        Wio  = W["B_W_ih"][gi*64:(gi+1)*64][SB]
        Wh12 = c["W_hh"][gi*44:(gi+1)*44][28:44, :12]
        Wic  = c["W_ih"][gi*44:(gi+1)*44][28:44]
        if gn in ("r", "z"):
            du = (h12_p[4, :148] @ Wh12.T + X[4, :148] @ Wic.T) - (hLB_p[4, :148] @ WhLo.T + X[4, :148] @ Wio.T)
        else:
            rt = rB_true[4, :148, :][:, SB]
            du = (X[4, :148] @ Wic.T + rt * (h12_p[4, :148] @ Wh12.T)) - (X[4, :148] @ Wio.T + rt * (hLB_p[4, :148] @ WhLo.T))
        m_grp = du[:, grp_By0].mean(axis=0)
        r_grp = np.sqrt(np.mean(du[:, grp_By0]**2))
        means.append(f"{gn}:rms={r_grp:.4f},mean={np.round(m_grp, 4)}")
    print(f"  {cname:13s}: " + " | ".join(means))
