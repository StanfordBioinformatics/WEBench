# WHY: Build "gain-weighted" balanced-truncation candidates: read rows weighted by the measured per-gate-type error gains from the diagnostic passes (V rows weight 1), same consistent projection construction as bt12v4 (P2 Gramian, Cr = C*Tr, exact steady-state offsets). Print analytic predicted read errors per group versus bt12v4. No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0); P2 = Pc + np.outer(sss, sss)
gain = {("A", "r"): 0.1829, ("A", "z"): 0.1726, ("A", "n"): 0.4827, ("A", "V"): 1.0, ("B", "r"): 0.0939, ("B", "z"): 0.0251, ("B", "n"): 0.2060, ("B", "V"): 1.0}
grp = [("A r", 0, 16), ("A z", 16, 32), ("A n", 32, 48), ("A V", 48, 52), ("B r", 52, 68), ("B z", 68, 84), ("B n", 84, 100), ("B V", 100, 104)]
def make(w):
    Tr, Tl, sv = bd.bt(P2, Call * w[:, None], 12)
    return Tr, Tl, sv
def analyze(Tr, Tl, label):
    Fr = Tl @ F @ Tr; Gr = Tl @ G
    Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr]); Pa = red.statcov(Fa, Ga)
    E = np.hstack([Call, -Call @ Tr])
    es = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
    qss = np.linalg.solve(np.eye(12) - Fr, Tl @ g0); offs = Call @ (sss - Tr @ qss)
    s = "%-28s" % label
    for nm, a, b in grp:
        if nm.endswith("V"): s += " | %s %s" % (nm, np.round(es[a:b], 4))
        else: s += " | %s %.4f" % (nm, np.sqrt((es[a:b]**2).mean()))
    print(s, "| max|eig| %.4f max|offs| %.4f" % (np.abs(np.linalg.eigvals(Fr)).max(), np.abs(offs).max()))
    return es
w_old = np.array([4.0 if g == "V" else 1.0 for (_, g) in names])
analyze(*make(w_old)[:2], "bt12v4 (gates 1, V 4)")
cands = {}
for lam in (1.0, 1.5, 2.0, 3.0):
    w = np.array([gain[(P, g)] * (lam if P == "A" else 1.0) for (P, g) in names])
    Tr, Tl, sv = make(w)
    analyze(Tr, Tl, "gain-weighted lam_A=%g" % lam)
    cands[lam] = (Tr, Tl)
for lam, nm in [(1.0, "cand_gw1"), (2.0, "cand_gw2")]:
    Tr, Tl = cands[lam]
    wts, info = bd.build(Tr, Tl, Pc=Pc)
    bd.save("/work/%s.npz" % nm, wts)
    np.savez("/work/%s_design.npz" % nm, Tr=Tr, Tl=Tl)
    print("saved", nm, "eps %.3g max|W_hh| %.3g max|V| %.3g" % (info["eps"], np.abs(wts["W_hh"]).max(), np.abs(wts["V"]).max()))
