# WHY: Build DC-interpolating variants of the gain-weighted balanced truncation: the right projection subspace is minimally tilted (in balanced coordinates) to contain the steady-state responses to the 3 control channels and the bias, so those DC gains are exact for every read. Analytic check of DC mismatch and stationary read errors (by channel group). No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0); P2 = Pc + np.outer(sss, sss)
gain = {("A", "r"): 0.1829, ("A", "z"): 0.1726, ("A", "n"): 0.4827, ("A", "V"): 1.0, ("B", "r"): 0.0939, ("B", "z"): 0.0251, ("B", "n"): 0.2060, ("B", "V"): 1.0}
grp = [("A r", 0, 16), ("A z", 16, 32), ("A n", 32, 48), ("A V", 48, 52), ("B r", 52, 68), ("B z", 68, 84), ("B n", 84, 100), ("B V", 100, 104)]
def full_bt(w):
    Cw = Call * w[:, None]
    Qo = red.dlyap(F.T, Cw.T @ Cw)
    Lc = np.linalg.cholesky((P2 + P2.T) / 2); Lo = np.linalg.cholesky((Qo + Qo.T) / 2)
    U, sv, Vt = np.linalg.svd(Lo.T @ Lc)
    Tb = Lc @ Vt.T @ np.diag(sv ** -0.5); Tbi = np.diag(sv ** -0.5) @ U.T @ Lo.T
    return Tb, Tbi, sv
def dc_variant(Tb, Tbi, d=12, dirs=None):
    Sdc = dirs
    sig = Tbi @ Sdc                      # balanced coordinates of DC directions
    s1 = sig[:d]
    Qf, _ = np.linalg.qr(s1, mode="complete")
    Nn = Qf[:, Sdc.shape[1]:]            # orthonormal complement of range(s1) in R^d
    Tr = np.hstack([Sdc, Tb[:, :d] @ Nn])
    Tl0 = Tbi[:d]
    Tl = np.linalg.solve(Tl0 @ Tr, Tl0)
    return Tr, Tl, np.abs(sig[d:]).max() / np.abs(sig[:d]).max()
def stat_by_mask(Fa, Ga, mask):
    Mk = np.diag(mask.astype(float))
    return red.statcov(Fa, Ga @ Mk)
def analyze(Tr, Tl, label):
    d = Tr.shape[1]
    Fr = Tl @ F @ Tr; Gr = Tl @ G
    Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr])
    E = np.hstack([Call, -Call @ Tr])
    out = {}
    for mk, m in [("all", np.ones(8)), ("ctrl", np.array([1, 1, 1, 0, 0, 0, 0, 0.])), ("rand", np.array([0, 0, 0, 1, 1, 1, 0, 0.])), ("pulse", np.array([0, 0, 0, 0, 0, 0, 1, 1.]))]:
        Pa = stat_by_mask(Fa, Ga, m)
        out[mk] = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
    qss = np.linalg.solve(np.eye(d) - Fr, Tl @ g0); offs = Call @ (sss - Tr @ qss)
    dd = Call @ Tr @ np.linalg.solve(np.eye(d) - Fr, Gr) - Call @ np.linalg.solve(I16 - F, G)
    print("=====", label, "| max|eig Fr| %.4f | max|offs| %.2e | DC mismatch rms: ctrl %.2e, rand %.4f, pulse %.4f" % (np.abs(np.linalg.eigvals(Fr)).max(), np.abs(offs).max(), np.sqrt((dd[:, :3]**2).mean()), np.sqrt((dd[:, 3:6]**2).mean()), np.sqrt((dd[:, 6:]**2).mean())))
    for nm, a, b in grp:
        if nm.endswith("V"): print("   %s all %s ctrl %s" % (nm, np.round(out["all"][a:b], 4), np.round(out["ctrl"][a:b], 4)))
        else: print("   %s rms: all %.4f ctrl %.4f rand %.4f pulse %.4f" % (nm, *[np.sqrt((out[k][a:b]**2).mean()) for k in ("all", "ctrl", "rand", "pulse")]))
Sdc = np.hstack([np.linalg.solve(I16 - F, G[:, :3]), sss[:, None]])
res = {}
for lam in (1.0, 2.0):
    w = np.array([gain[(P, g)] * (lam if P == "A" else 1.0) for (P, g) in names])
    Tb, Tbi, sv = full_bt(w)
    analyze(Tb[:, :12], Tbi[:12], "gw lam=%g (plain BT)" % lam)
    Tr, Tl, ratio = dc_variant(Tb, Tbi, dirs=Sdc)
    print("   DC directions: relative size outside BT subspace (balanced coords): %.4f ; check Tl Tr = I: %.2e" % (ratio, np.abs(Tl @ Tr - np.eye(12)).max()))
    analyze(Tr, Tl, "gw lam=%g + DC interpolation" % lam)
    res[lam] = (Tr, Tl)
for lam, nm in [(1.0, "cand_gw1dc"), (2.0, "cand_gw2dc")]:
    Tr, Tl = res[lam]
    wts, info = bd.build(Tr, Tl, Pc=Pc)
    bd.save("/work/%s.npz" % nm, wts)
    np.savez("/work/%s_design.npz" % nm, Tr=Tr, Tl=Tl)
    print("saved", nm, "eps %.3g max|W_hh| %.3g max|V| %.3g max|Delta| %.2e" % (info["eps"], np.abs(wts["W_hh"]).max(), np.abs(wts["V"]).max(), np.abs(info["Delta"]).max()))
