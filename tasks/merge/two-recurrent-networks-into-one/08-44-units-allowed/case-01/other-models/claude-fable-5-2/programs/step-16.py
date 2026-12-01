# WHY: Weight+input-law analysis: for the actual candidates' reductions, predict read-error std analytically and split it by input channel group; compare the prediction with the measured read errors from pass 3 (printed earlier) to validate the analytic model. No network is run.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla, builder as bd
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0 = bd.F, bd.G, bd.g0
Call, names = bd.reads_all()
def statcov_mask(Fm, Gm, mask):
    Mk = np.diag(mask.astype(float))
    P = sla.solve_discrete_lyapunov(Fm, Gm @ Mk @ bd.Rx(0) @ Mk @ Gm.T)
    Ft = np.eye(Fm.shape[0])
    for tau in range(1, 48):
        Ft = Ft @ Fm
        X = sla.solve_discrete_lyapunov(Fm, Gm @ Mk @ bd.Rx(tau) @ Mk @ Gm.T)
        P += X @ Ft.T + Ft @ X.T
    return P
Pc = bd.statcov(F, G); sss = bd.s_ss(); P2 = Pc + np.outer(sss, sss)
masks = {"all": np.ones(8, bool), "ctrl": np.array([1, 1, 1, 0, 0, 0, 0, 0], bool), "rand": np.array([0, 0, 0, 1, 1, 1, 0, 0], bool), "pulse": np.array([0, 0, 0, 0, 0, 0, 1, 1], bool)}
def analyze(Tr, Tl, label):
    Fr = Tl @ F @ Tr; Gr = Tl @ G
    Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr]); E = np.hstack([Call, -Call @ Tr])
    print("=====", label)
    res = {}
    for mk, m in masks.items():
        Pa = statcov_mask(Fa, Ga, m)
        res[mk] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
    i = 0
    for P in "AB":
        for g in "rznV":
            nrow = 4 if g == "V" else 16
            sl = slice(i, i + nrow); i += nrow
            if g == "V":
                for mk in masks: print("  ", P, g, mk, res[mk][sl])
            else:
                print("  ", P, g, "rms over units: " + " ".join("%s %.4f" % (mk, np.sqrt((res[mk][sl]**2).mean())) for mk in masks))
                if P == "A": print("      all per unit:", res["all"][sl])
    # DC gain mismatch for control channels and for bias
    dc_full = Call @ np.linalg.solve(np.eye(16) - F, G); dc_red = Call @ Tr @ np.linalg.solve(np.eye(Tr.shape[1]) - Fr, Gr)
    dd = dc_red - dc_full
    print("   DC gain mismatch (ctrl channels) rms per read group:", [round(float(np.sqrt((dd[a:b, :3]**2).mean())), 4) for a, b in [(0, 16), (16, 32), (32, 48), (48, 52), (52, 68), (68, 84), (84, 100), (100, 104)]])
    print("   DC gain full rms per group:", [round(float(np.sqrt((dc_full[a:b, :3]**2).mean())), 4) for a, b in [(0, 16), (16, 32), (32, 48), (48, 52), (52, 68), (68, 84), (84, 100), (100, 104)]])
    return res
Tr, Tl, sv = bd.bt(P2, Call, 12); analyze(Tr, Tl, "bt12 (unit weights, P2)")
Wt = np.array([4.0 if g == "V" else 1.0 for (_, g) in names])
Tr4, Tl4, sv4 = bd.bt(P2, Call * Wt[:, None], 12); analyze(Tr4, Tl4, "bt12v4 (V x4, P2)")
