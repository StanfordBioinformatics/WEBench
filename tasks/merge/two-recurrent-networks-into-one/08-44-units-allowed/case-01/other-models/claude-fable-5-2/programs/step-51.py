# WHY: Build candidate "reln": derivative-bound gate weights (n 1/2, r,z 1/8, V 1) with each source's gate-read rows normalized by that source's analytic rms stationary read std (relative-accuracy normalization, from weights + input law only). Same consistent balanced-truncation construction. Print analytic predicted read errors. No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0); P2 = Pc + np.outer(sss, sss)
rstd = np.sqrt(np.einsum("ij,jk,ik->i", Call, Pc, Call))
sig = {"A": np.sqrt((rstd[0:48]**2).mean()), "B": np.sqrt((rstd[52:100]**2).mean())}
sref = np.sqrt(sig["A"] * sig["B"])
print("rms stationary gate-read std: A %.4f B %.4f, ref %.4f ; per gate type A: %s B: %s" % (sig["A"], sig["B"], sref, [round(float(np.sqrt((rstd[a:a + 16]**2).mean())), 3) for a in (0, 16, 32)], [round(float(np.sqrt((rstd[a:a + 16]**2).mean())), 3) for a in (52, 68, 84)]))
f = {"V": 1.0, "n": 0.5, "r": 0.125, "z": 0.125}
w = np.array([f[g] if g == "V" else f[g] * sref / sig[P] for (P, g) in names])
print("weights: A n %.3f r,z %.3f | B n %.3f r,z %.3f | V 1" % (0.5 * sref / sig["A"], 0.125 * sref / sig["A"], 0.5 * sref / sig["B"], 0.125 * sref / sig["B"]))
Tr, Tl, sv = bd.bt(P2, Call * w[:, None], 12)
Fr = Tl @ F @ Tr; Gr = Tl @ G
Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr]); Pa = red.statcov(Fa, Ga)
E = np.hstack([Call, -Call @ Tr]); es = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
grp = [("A r", 0, 16), ("A z", 16, 32), ("A n", 32, 48), ("A V", 48, 52), ("B r", 52, 68), ("B z", 68, 84), ("B n", 84, 100), ("B V", 100, 104)]
print("HSV tail:", np.round(sv[10:], 4), "max|eig Fr| %.4f" % np.abs(np.linalg.eigvals(Fr)).max())
print(" | ".join(("%s %s" % (nm, np.round(es[a:b], 4))) if nm.endswith("V") else ("%s %.4f" % (nm, np.sqrt((es[a:b]**2).mean()))) for nm, a, b in grp))
wts, info = bd.build(Tr, Tl, Pc=Pc)
bd.save("/work/cand_reln.npz", wts)
np.savez("/work/cand_reln_design.npz", Tr=Tr, Tl=Tl, w=w)
print("saved cand_reln eps %.3g max|W_hh| %.3g max|V| %.3g max|Delta| %.2e" % (info["eps"], np.abs(wts["W_hh"]).max(), np.abs(wts["V"]).max(), np.abs(info["Delta"]).max()))
