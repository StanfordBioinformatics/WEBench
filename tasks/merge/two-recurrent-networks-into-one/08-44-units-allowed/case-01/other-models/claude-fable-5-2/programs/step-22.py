# WHY: Build candidate "pb_v4": balanced truncation with simple static weights (V rows x4, gate rows x1) using the input-law state covariance plus the time-averaged (1/256) bias start-up response; reduced bias drive chosen by weight-space least squares on the start-up transient; exact steady-state offsets. Print analytic predicted read errors (stationary and initial transient). No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0)
PB = Pc + sla.solve_discrete_lyapunov(F, np.outer(sss, sss)) / 256.0
def bias_fit_w(Fr, Cr, w):
    Cw = Call * w[:, None]; Crw = Cr * w[:, None]; dd = Fr.shape[0]
    Qr = red.dlyap(Fr.T, Crw.T @ Crw)
    Y = np.linalg.solve(np.eye(dd * 16) - np.kron(F.T, Fr.T), (Crw.T @ Cw).reshape(-1, order="F")).reshape(dd, 16, order="F")
    return np.linalg.solve(Qr, Y @ sss)
def make(vw, Pm, d=12):
    w = np.array([vw if g == "V" else 1.0 for (_, g) in names])
    Qo = red.dlyap(F.T, (Call * w[:, None]).T @ (Call * w[:, None]))
    Tr, Tl, sv = red.bt_PQ(Pm, Qo, d)
    Fr = Tl @ F @ Tr; Gr = Tl @ G; Cr = Call @ Tr
    qt = bias_fit_w(Fr, Cr, w)
    return dict(Fr=Fr, Gr=Gr, Cr=Cr, qt=qt, Tr=Tr, Tl=Tl, sv=sv, w=w)
def analyze(ds, label):
    Fr, Gr, Cr, qt = ds["Fr"], ds["Gr"], ds["Cr"], ds["qt"]
    Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr]); Pa = red.statcov(Fa, Ga)
    E = np.hstack([Call, -Cr])
    es = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
    offs = Call @ sss - Cr @ qt
    w0 = np.concatenate([sss, qt]); D = red.dlyap(Fa, np.outer(w0, w0))
    tr = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, D, E), 0) / 256.0)
    print("=====", label, "max|eig Fr| %.4f" % np.abs(np.linalg.eigvals(Fr)).max(), "HSV tail:", np.round(ds["sv"][10:], 4))
    grp = [("A r", 0, 16), ("A z", 16, 32), ("A n", 32, 48), ("A V", 48, 52), ("B r", 52, 68), ("B z", 68, 84), ("B n", 84, 100), ("B V", 100, 104)]
    for nm, a, b in grp:
        if nm.endswith("V"):
            print("  ", nm, "stationary err:", es[a:b], "| transient (rms over 256 steps):", tr[a:b], "| initial offset:", offs[a:b])
        else:
            print("  ", nm, "stationary err rms %.4f max %.4f | transient rms %.4f | initial offset rms %.4f max %.4f" % (np.sqrt((es[a:b]**2).mean()), es[a:b].max(), np.sqrt((tr[a:b]**2).mean()), np.sqrt((offs[a:b]**2).mean()), np.abs(offs[a:b]).max()))
    return es
P2 = Pc + np.outer(sss, sss)
old = make(4.0, P2); analyze(old, "old bt12v4-like (P2, V x4) [with LS bias fit]")
new = make(4.0, PB); analyze(new, "pb_v4 (PB, V x4)")
mdl_R0 = red.statcov(sla.block_diag(F, new["Fr"]), np.vstack([G, new["Gr"]]))
w, info = red.build_from(new["Fr"], new["Gr"], new["Cr"], new["qt"], sss, Rqq=mdl_R0[16:, 16:])
bd.save("/work/cand_pb_v4.npz", w)
np.savez("/work/cand_pb_v4_design.npz", Fr=new["Fr"], Gr=new["Gr"], Cr=new["Cr"], qt=new["qt"], sss=sss)
print("saved cand_pb_v4: eps %.3g max|W_hh| %.3g max|V| %.3g" % (info["eps"], np.abs(w["W_hh"]).max(), np.abs(w["V"]).max()))
# also an intermediate bias weighting for comparison: P = Pc + 0.1 * s_ss s_ss^T
mid = make(4.0, Pc + 0.1 * np.outer(sss, sss)); analyze(mid, "mid (Pc + 0.1 s_ss s_ss^T, V x4)")
mdl_R0m = red.statcov(sla.block_diag(F, mid["Fr"]), np.vstack([G, mid["Gr"]]))
w2, info2 = red.build_from(mid["Fr"], mid["Gr"], mid["Cr"], mid["qt"], sss, Rqq=mdl_R0m[16:, 16:])
bd.save("/work/cand_mid_v4.npz", w2)
np.savez("/work/cand_mid_v4_design.npz", Fr=mid["Fr"], Gr=mid["Gr"], Cr=mid["Cr"], qt=mid["qt"], sss=sss)
print("saved cand_mid_v4: eps %.3g" % info2["eps"])
