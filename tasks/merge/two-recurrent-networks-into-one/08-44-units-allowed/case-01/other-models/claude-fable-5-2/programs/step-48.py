# WHY: Build candidate "db" (derivative-bound weights): same consistent balanced-truncation construction, read weights fixed a priori from the GRU equations (V rows 1, n-gate rows 1/2, r- and z-gate rows 1/8), no measured quantities. Print analytic predicted read errors; assemble a 16-sequence input file (batches 0 and 3). No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0); P2 = Pc + np.outer(sss, sss)
wmap = {"V": 1.0, "n": 0.5, "r": 0.125, "z": 0.125}
w = np.array([wmap[g] for (_, g) in names])
Tr, Tl, sv = bd.bt(P2, Call * w[:, None], 12)
Fr = Tl @ F @ Tr; Gr = Tl @ G
Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr]); Pa = red.statcov(Fa, Ga)
E = np.hstack([Call, -Call @ Tr]); es = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", E, Pa, E), 0))
grp = [("A r", 0, 16), ("A z", 16, 32), ("A n", 32, 48), ("A V", 48, 52), ("B r", 52, 68), ("B z", 68, 84), ("B n", 84, 100), ("B V", 100, 104)]
print("HSV:", np.round(sv, 4), "max|eig Fr| %.4f" % np.abs(np.linalg.eigvals(Fr)).max())
print(" | ".join(("%s %s" % (nm, np.round(es[a:b], 4))) if nm.endswith("V") else ("%s %.4f" % (nm, np.sqrt((es[a:b]**2).mean()))) for nm, a, b in grp))
wts, info = bd.build(Tr, Tl, Pc=Pc)
bd.save("/work/cand_db.npz", wts)
np.savez("/work/cand_db_design.npz", Tr=Tr, Tl=Tl)
print("saved cand_db eps %.3g max|W_hh| %.3g max|V| %.3g max|Delta| %.2e" % (info["eps"], np.abs(wts["W_hh"]).max(), np.abs(wts["V"]).max(), np.abs(info["Delta"]).max()))
pool = np.load("/work/pool.npy")
np.save("/work/val16_c.npy", np.concatenate([pool[0:8], pool[24:32]]))
print(np.allclose(pool[24:32], np.load("/work/in8_3.npy")))
