# WHY: Build diagnostic hybrid candidates (design: exact plant units + reduced plant units + one source's gated units; a chosen group of reads uses the reduced plant, everything else the exact plant) to measure, via EXECUTE, how much output error each read group's truncation error causes. No network is run here.
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla
import builder as bd, red
F, G, g0, Call, names = red.F, red.G, red.g0, red.Call, red.names
I16 = np.eye(16)
Pc = red.statcov(F, G); sss = np.linalg.solve(I16 - F, g0)
P2 = Pc + np.outer(sss, sss)
Wt = np.array([4.0 if g == "V" else 1.0 for (_, g) in names])
Tr, Tl, sv = bd.bt(P2, Call * Wt[:, None], 12)
Fr = Tl @ F @ Tr; Gr = Tl @ G; gr = Tl @ g0
qss = np.linalg.solve(np.eye(12) - Fr, gr)
Cr = Call @ Tr; offs = Call @ sss - Cr @ qss
# check this reproduces cand_bt12v4's reduced-plant weights
cb = np.load("/work/cand_bt12v4.npz")
print("Fr matches saved candidate:", np.abs(cb["W_hh"][2 * 44:2 * 44 + 12, :12] - Fr).max())
np.savez("/work/bt12v4_design.npz", Fr=Fr, Gr=Gr, Cr=Cr, qt=qss, sss=sss, Tr=Tr, Tl=Tl)
Rq = red.statcov(Fr, Gr)
eps2 = 2e-4 / max(np.sqrt(np.diag(Rq)).max(), np.abs(qss).max())
eps1 = 2e-4 / max(np.sqrt(np.diag(Pc)).max(), np.abs(sss).max())
def build_hybrid(sname, reduced_groups, H=44):
    W_ih = np.zeros((3 * H, 8)); W_hh = np.zeros((3 * H, H)); b_ih = np.zeros(3 * H); b_hh = np.zeros(3 * H); V = np.zeros((8, H)); c = np.zeros(8)
    P1 = np.arange(16); P2i = 16 + np.arange(12); idx = 28 + np.arange(16)
    for Pi, Fm, Gm, gm, ep in [(P1, F, G, g0, eps1), (P2i, Fr, Gr, gr, eps2)]:
        b_ih[Pi] = 40.0; b_ih[H + Pi] = -40.0
        W_ih[2 * H + Pi] = ep * Gm; b_ih[2 * H + Pi] = ep * gm
        W_hh[np.ix_(2 * H + Pi, Pi)] = Fm
    sd = bd.SRC[sname]; N = sd["N"]; rows = red.SRCI[sname]["rows"]
    for g, gn in enumerate("rzn"):
        rr = g * H + idx; rd = rows[g * 16:(g + 1) * 16]
        W_ih[rr] = sd["Wi"][g][N]
        W_hh[np.ix_(rr, idx)] = sd["Wh"][g][np.ix_(N, N)]
        b_ih[rr] = sd["bi"][g][N]
        if gn in reduced_groups:
            W_hh[np.ix_(rr, P2i)] = Cr[rd] / eps2; b_hh[rr] = sd["bh"][g][N] + offs[rd]
        else:
            W_hh[np.ix_(rr, P1)] = Call[rd] / eps1; b_hh[rr] = sd["bh"][g][N]
    o = np.arange(4) + (0 if sname == "A" else 4); rd = rows[48:]
    if "V" in reduced_groups:
        V[np.ix_(o, P2i)] = Cr[rd] / eps2; c[o] = sd["c"] + offs[rd]
    else:
        V[np.ix_(o, P1)] = Call[rd] / eps1; c[o] = sd["c"]
    V[np.ix_(o, idx)] = sd["V"][:, N]
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
for sname in "AB":
    for grp in ["r", "z", "n"]:
        w = build_hybrid(sname, [grp]); bd.save("/work/hyb_%s_%s.npz" % (sname, grp), w)
        print("saved hyb_%s_%s" % (sname, grp), "max|W_hh| %.3g" % np.abs(w["W_hh"]).max())
