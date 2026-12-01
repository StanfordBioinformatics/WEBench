# WHY: Write the constructive builder (design: shared linear plant units in tanh-linear regime with z=0,r=1; gated units copied from sources with plant reads re-expressed through the reduced plant state; constant offsets folded into biases). Build two exact validation candidates and two balanced-truncation candidates. No network is run here.
code = r'''
import numpy as np, scipy.linalg as sla
S = np.load("/work/src.npz"); PL = np.load("/work/plant.npz")
F, G, g0, QA, QB = PL["F"], PL["G"], PL["g0"], PL["QA"], PL["QB"]
HS = 64
def src(P):
    Wih = S[P + "_W_ih"]; Whh = S[P + "_W_hh"]; bih = S[P + "_b_ih"]; bhh = S[P + "_b_hh"]
    N = np.where(np.abs(Whh[:HS]).sum(1) > 0)[0]; L = np.where(np.abs(Whh[:HS]).sum(1) == 0)[0]
    return dict(Wi=[Wih[:HS], Wih[HS:2*HS], Wih[2*HS:]], Wh=[Whh[:HS], Whh[HS:2*HS], Whh[2*HS:]], bi=[bih[:HS], bih[HS:2*HS], bih[2*HS:]], bh=[bhh[:HS], bhh[HS:2*HS], bhh[2*HS:]],
                V=S[P + "_V"], c=S[P + "_c"], N=N, L=L, Q=(QA if P == "A" else QB))
SRC = {"A": src("A"), "B": src("B")}
def reads_all():
    rows = []; names = []
    for P in "AB":
        d = SRC[P]
        for g, nm in enumerate("rzn"):
            rows.append(d["Wh"][g][np.ix_(d["N"], d["L"])] @ d["Q"]); names += [(P, nm)] * 16
        rows.append(d["V"][:, d["L"]] @ d["Q"]); names += [(P, "V")] * 4
    return np.vstack(rows), names
ell = np.arange(8, 49); Eell = ell.mean(); var_ctrl = (129**2 - 1) / 12 / 64**2
_k = np.arange(16, 65); var_rand = (_k * (_k + 1)).mean() / (3 * 4096)
_kk = np.arange(32, 65); Ea2 = (_kk**2).mean() / 4096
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
def s_ss():
    return np.linalg.solve(np.eye(16) - F, g0)
def bt(Pm, Cw, d):
    Qo = sla.solve_discrete_lyapunov(F.T, Cw.T @ Cw)
    Lc = np.linalg.cholesky((Pm + Pm.T) / 2); Lo = np.linalg.cholesky((Qo + Qo.T) / 2)
    U, sv, Vt = np.linalg.svd(Lo.T @ Lc)
    T = Lc @ Vt.T @ np.diag(sv ** -0.5); Ti = np.diag(sv ** -0.5) @ U.T @ Lo.T
    return T[:, :d], Ti[:d], sv
def build(Tr, Tl, include=("A", "B"), H=44, eps=None, Pc=None, fold_offset=True):
    d = Tr.shape[1]
    Fr = Tl @ F @ Tr; Gr = Tl @ G; gr = Tl @ g0
    qss = np.linalg.solve(np.eye(d) - Fr, gr)
    Delta = s_ss() - Tr @ qss if fold_offset else np.zeros(16)
    if eps is None:
        sq = np.sqrt(np.diag(Tl @ Pc @ Tl.T)).max() if Pc is not None else 1.0
        eps = 2e-4 / max(sq, np.abs(qss).max())
    W_ih = np.zeros((3 * H, 8)); W_hh = np.zeros((3 * H, H)); b_ih = np.zeros(3 * H); b_hh = np.zeros(3 * H); V = np.zeros((8, H)); c = np.zeros(8)
    P = np.arange(d)
    b_ih[P] = 40.0            # reset gate = 1 for plant units
    b_ih[H + P] = -40.0       # update gate = 0 for plant units
    W_ih[2 * H + P] = eps * Gr; b_ih[2 * H + P] = eps * gr
    W_hh[np.ix_(2 * H + P, P)] = Fr
    off = d
    for sname in include:
        sd = SRC[sname]; N, L, Qx = sd["N"], sd["L"], sd["Q"]
        idx = off + np.arange(16)
        for g in range(3):
            rows = g * H + idx
            CQ = sd["Wh"][g][np.ix_(N, L)] @ Qx
            W_ih[rows] = sd["Wi"][g][N]
            W_hh[np.ix_(rows, P)] = CQ @ Tr / eps
            W_hh[np.ix_(rows, idx)] = sd["Wh"][g][np.ix_(N, N)]
            b_ih[rows] = sd["bi"][g][N]; b_hh[rows] = sd["bh"][g][N] + CQ @ Delta
        o = np.arange(4) + (0 if sname == "A" else 4)
        VQ = sd["V"][:, L] @ Qx
        V[np.ix_(o, P)] = VQ @ Tr / eps; V[np.ix_(o, idx)] = sd["V"][:, N]; c[o] = sd["c"] + VQ @ Delta
        off += 16
    assert off <= H
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c), dict(eps=eps, Delta=Delta, Fr=Fr, Gr=Gr, gr=gr)
def save(path, w):
    for k, v in w.items():
        assert np.all(np.isfinite(v)) and np.abs(v).max() <= 1e8, (k, np.abs(v).max())
    np.savez(path, **{k: np.asarray(v, dtype=np.float64) for k, v in w.items()})
'''
open("/work/builder.py", "w").write(code)
import sys; sys.path.insert(0, "/work")
import numpy as np, builder as bd
Pc = bd.statcov(bd.F, bd.G)
I16 = np.eye(16)
for nm in "AB":
    w, info = bd.build(I16, I16, include=(nm,), Pc=Pc)
    bd.save("/work/cand_exact%s.npz" % nm, w)
    print("exact", nm, "eps=%.3g" % info["eps"], "max|W_hh|=%.3g max|V|=%.3g |Delta|=%.2g" % (np.abs(w["W_hh"]).max(), np.abs(w["V"]).max(), np.abs(info["Delta"]).max()))
Call, names = bd.reads_all()
sss = bd.s_ss()
P2 = Pc + np.outer(sss, sss)
Tr, Tl, sv = bd.bt(P2, Call, 12)
print("HSV (second-moment Gramian):", np.round(sv, 4))
w, info = bd.build(Tr, Tl, Pc=Pc)
bd.save("/work/cand_bt12.npz", w)
print("bt12 eps=%.3g max|W_hh|=%.3g max|V|=%.3g max|Delta|=%.3g max|C Delta|=%.3g" % (info["eps"], np.abs(w["W_hh"]).max(), np.abs(w["V"]).max(), np.abs(info["Delta"]).max(), np.abs(Call @ info["Delta"]).max()))
Wt = np.array([4.0 if g == "V" else 1.0 for (_, g) in names])
Tr4, Tl4, sv4 = bd.bt(P2, Call * Wt[:, None], 12)
w4, info4 = bd.build(Tr4, Tl4, Pc=Pc)
bd.save("/work/cand_bt12v4.npz", w4)
print("bt12v4 eps=%.3g max|W_hh|=%.3g max|C Delta|=%.3g" % (info4["eps"], np.abs(w4["W_hh"]).max(), np.abs(Call @ info4["Delta"]).max()))
for f in ["cand_exactA", "cand_exactB", "cand_bt12", "cand_bt12v4"]:
    z = np.load("/work/%s.npz" % f); print(f, {k: z[k].shape for k in z.files})
