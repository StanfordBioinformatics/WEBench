# WHY: Weight/input-law-only analysis: balanced truncation of the shared 16-state plant (input-law state covariance x observability Gramian of all reads); compute analytically the stationary error of every read for reduced orders 12..15. No network is run.
import numpy as np, scipy.linalg as sla
np.set_printoptions(linewidth=220, precision=4, suppress=True)
S = np.load("/work/src.npz"); PL = np.load("/work/plant.npz")
F, G, g0, QA, QB = PL["F"], PL["G"], PL["g0"], PL["QA"], PL["QB"]
H = 64
def reads(P, Qx):
    Whh = S[P + "_W_hh"]; V = S[P + "_V"]
    N = np.where(np.abs(Whh[:H]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:H]).sum(1) == 0)[0]
    return dict(r=Whh[:H][np.ix_(N, L)] @ Qx, z=Whh[H:2*H][np.ix_(N, L)] @ Qx, n=Whh[2*H:][np.ix_(N, L)] @ Qx, V=V[:, L] @ Qx)
rA, rB = reads("A", QA), reads("B", QB)
names = [("A", g) for g in "rznV"] + [("B", g) for g in "rznV"]
Call = np.vstack([rA[g] for g in "rznV"] + [rB[g] for g in "rznV"])
ell = np.arange(8, 49); Eell = ell.mean(); var_ctrl = (129**2 - 1) / 12 / 64**2
k = np.arange(16, 65); var_rand = (k * (k + 1)).mean() / (3 * 4096)
kk = np.arange(32, 65); Ea2 = (kk**2).mean() / 4096
def Rx(tau):
    R = np.zeros((8, 8))
    rho = np.maximum(ell - tau, 0).mean() / Eell
    for ch in range(3): R[ch, ch] = var_ctrl * rho
    if tau == 0:
        for ch in range(3, 6): R[ch, ch] = var_rand
    sp = sum(max(Lp - tau, 0) for Lp in (1, 2, 3)) / 3 / 25
    R[6, 6] = sp * Ea2; R[7, 7] = sp * 0.75 * Ea2; R[6, 7] = R[7, 6] = sp * 0.25 * Ea2
    return R
def statcov(Fm, Gm):
    P = sla.solve_discrete_lyapunov(Fm, Gm @ Rx(0) @ Gm.T)
    Ft = np.eye(Fm.shape[0])
    for tau in range(1, 48):
        Ft = Ft @ Fm
        X = sla.solve_discrete_lyapunov(Fm, Gm @ Rx(tau) @ Gm.T)
        P += X @ Ft.T + Ft @ X.T
    return P
Pc = statcov(F, G)
s_ss = np.linalg.solve(np.eye(16) - F, g0)
print("bias-driven steady state s_ss:", s_ss, " | rms state std:", np.sqrt(np.diag(Pc)))
print("steady-state read offsets C s_ss: max abs %.4f, rms %.4f" % (np.abs(Call @ s_ss).max(), np.sqrt(((Call @ s_ss)**2).mean())))
def bt(Pm, Cw, d):
    Qo = sla.solve_discrete_lyapunov(F.T, Cw.T @ Cw)
    Lc = np.linalg.cholesky((Pm + Pm.T) / 2 + 1e-18 * np.eye(16))
    Lo = np.linalg.cholesky((Qo + Qo.T) / 2)
    U, sv, Vt = np.linalg.svd(Lo.T @ Lc)
    T = Lc @ Vt.T @ np.diag(sv ** -0.5); Ti = np.diag(sv ** -0.5) @ U.T @ Lo.T
    return T[:, :d], Ti[:d], sv
def err_report(Tr, Tl, label, verbose=True):
    d = Tr.shape[1]
    Fr = Tl @ F @ Tr; Gr = Tl @ G
    Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr])
    Pa = statcov(Fa, Ga)
    E = np.hstack([Call, -Call @ Tr])
    ev = np.einsum("ij,jk,ik->i", E, Pa, E); rv = np.einsum("ij,jk,ik->i", Call, Pc, Call)
    es = np.sqrt(np.maximum(ev, 0)); rs = np.sqrt(rv)
    out = {}
    i = 0
    for (P, g) in names:
        nrow = 4 if g == "V" else 16
        out[(P, g)] = (es[i:i + nrow], rs[i:i + nrow]); i += nrow
    print("---", label, "d=%d" % d, "max|eig Fr|=%.4f" % np.abs(np.linalg.eigvals(Fr)).max(), "total err rms %.4f (total read rms %.3f)" % (np.sqrt(ev.sum()), np.sqrt(rv.sum())))
    if verbose:
        for key, (e, r) in out.items():
            print("  ", key, "abs err std:", np.round(e, 3), "| rel:", np.round(e / r, 3))
    else:
        print("   " + " ".join("%s%s: max abs %.3f rms abs %.3f" % (P, g, e.max(), np.sqrt((e**2).mean())) for (P, g), (e, r) in out.items()))
    return out
for d in (12, 13, 14, 15):
    Tr, Tl, sv = bt(Pc, Call, d)
    if d == 12: print("HSV:", np.round(sv, 4))
    err_report(Tr, Tl, "BT colored, unit weights", verbose=(d == 12))
# variant: V rows weighted x4
Wt = np.ones(Call.shape[0]); idx = 0
for (P, g) in names:
    nrow = 4 if g == "V" else 16
    if g == "V": Wt[idx:idx + nrow] = 4.0
    idx += nrow
Tr, Tl, sv = bt(Pc, Call * Wt[:, None], 12)
err_report(Tr, Tl, "BT colored, V x4")
