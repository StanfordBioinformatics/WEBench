
import numpy as np, scipy.linalg as sla
import builder as bd
F, G, g0 = bd.F, bd.G, bd.g0
Call, names = bd.reads_all()
I16 = np.eye(16)
ell = np.arange(8, 49)
rho_c = np.array([np.maximum(ell - m, 0).mean() / ell.mean() for m in range(48)])
rho_p = np.array([1.0, 0.5, 1.0 / 6.0])
Rc = np.zeros((8, 8)); Rc[[0, 1, 2], [0, 1, 2]] = bd.var_ctrl
Rr = np.zeros((8, 8)); Rr[[3, 4, 5], [3, 4, 5]] = bd.var_rand
Rp = np.zeros((8, 8)); Rp[6, 6] = 0.08 * bd.Ea2; Rp[7, 7] = 0.08 * 0.75 * bd.Ea2; Rp[6, 7] = Rp[7, 6] = 0.08 * 0.25 * bd.Ea2
assert np.allclose(bd.Rx(0), Rc + Rr + Rp) and np.allclose(bd.Rx(1), rho_c[1] * Rc + rho_p[1] * Rp) and np.allclose(bd.Rx(2), rho_c[2] * Rc + rho_p[2] * Rp) and np.allclose(bd.Rx(5), rho_c[5] * Rc)
def dlyap(A, Q): return sla.solve_discrete_lyapunov(A, Q)
def poly(Fm, rho):
    out = np.zeros_like(Fm); Pw = np.eye(Fm.shape[0])
    for m in range(1, len(rho)):
        Pw = Pw @ Fm; out += rho[m] * Pw
    return out
def statcov(Fm, Gm):
    Lr = dlyap(Fm, Gm @ Rr @ Gm.T); Lc = dlyap(Fm, Gm @ Rc @ Gm.T); Lp = dlyap(Fm, Gm @ Rp @ Gm.T)
    Phc = poly(Fm, rho_c); Php = poly(Fm, rho_p)
    return Lr + Lc + Lp + Lc @ Phc.T + Phc @ Lc + Lp @ Php.T + Php @ Lp
def autocov(Fm, Gm, M):
    n = Fm.shape[0]
    R = [statcov(Fm, Gm)]
    powers = [np.eye(n)]
    for k in range(1, 48): powers.append(powers[-1] @ Fm)
    for m in range(1, M + 1):
        nxt = R[-1] @ Fm.T
        if m <= 47:
            Sc = sum(rho_c[k + m] * powers[k] for k in range(0, 48 - m))
            Nm = Sc @ Gm @ Rc
            if m <= 2:
                Sp = sum(rho_p[k + m] * powers[k] for k in range(0, 3 - m))
                Nm = Nm + Sp @ Gm @ Rp
            nxt = nxt + Nm @ Gm.T
        R.append(nxt)
    return np.array(R)
SENS = np.load("/work/sens.npz"); R1 = np.load("/work/pass_1.npz")
SRCI = {}
row0 = {"A": 0, "B": 52}
for P in "AB":
    sd = bd.SRC[P]; y = R1[P + "__outputs"]
    SST = float(y.reshape(-1, 4).var(0).sum())
    kap = np.concatenate([SENS[P + "_kr_rms"], SENS[P + "_kz_rms"], SENS[P + "_kn_rms"]])
    Jbar = SENS[P + "_Jbar"]; VN = sd["V"][:, sd["N"]]
    Qxi = dlyap(Jbar.T, VN.T @ VN)
    SRCI[P] = dict(SST=SST, kap=kap, Jbar=Jbar, VN=VN, Qxi=Qxi, rows=np.arange(row0[P], row0[P] + 52))
def gammas(P, M):
    d = SRCI[P]; out = np.zeros((M + 1, 16)); Jm = np.eye(16)
    for m in range(M + 1):
        out[m] = np.diag(d["Qxi"] @ Jm); Jm = Jm @ d["Jbar"]
    return out
def enns_Q(static=False):
    Qw = np.zeros((16, 16))
    for P in "AB":
        d = SRCI[P]; C = Call[d["rows"]]
        CV = C[48:]
        Qw += dlyap(F.T, CV.T @ CV) / d["SST"]
        for i in range(48):
            j = i % 16
            if static:
                Qw += d["kap"][i]**2 * d["Qxi"][j, j] / d["SST"] * dlyap(F.T, np.outer(C[i], C[i]))
            else:
                Aa = np.zeros((32, 32)); Aa[:16, :16] = F; Aa[16:, 16:] = d["Jbar"]; Aa[16 + j, :16] = C[i]
                Ca = np.hstack([np.zeros((4, 16)), d["VN"]])
                Qa = dlyap(Aa.T, Ca.T @ Ca)
                Qw += d["kap"][i]**2 / d["SST"] * Qa[:16, :16]
    return (Qw + Qw.T) / 2
def bt_PQ(Pm, Qo, d):
    Lc = np.linalg.cholesky((Pm + Pm.T) / 2); Lo = np.linalg.cholesky((Qo + Qo.T) / 2)
    U, sv, Vt = np.linalg.svd(Lo.T @ Lc)
    T = Lc @ Vt.T @ np.diag(sv ** -0.5); Ti = np.diag(sv ** -0.5) @ U.T @ Lo.T
    return T[:, :d], Ti[:d], sv
class Model:
    def __init__(self, Fr, Gr, M=500):
        self.Fr, self.Gr = Fr, Gr; self.d = Fr.shape[0]; self.M = M
        Fa = sla.block_diag(F, Fr); Ga = np.vstack([G, Gr])
        self.R = autocov(Fa, Ga, M)
        self.R0 = self.R[0]; self.Rsym = self.R[1:] + np.transpose(self.R[1:], (0, 2, 1))
        self.Mj = {}
        for P in "AB":
            gam = gammas(P, M)
            self.Mj[P] = [gam[0, j] * self.R0 + np.tensordot(gam[1:, j], self.Rsym, axes=(0, 0)) for j in range(16)]
    def refit(self):
        Cr = np.zeros((104, self.d))
        for P in "AB":
            rows = SRCI[P]["rows"]
            for i in range(48):
                Mm = self.Mj[P][i % 16]
                Cr[rows[i]] = np.linalg.solve(Mm[16:, 16:], Mm[16:, :16] @ Call[rows[i]])
            Cr[rows[48:]] = np.linalg.solve(self.R0[16:, 16:], self.R0[16:, :16] @ Call[rows[48:]].T).T
        return Cr
    def predict(self, Cr):
        out = {}
        for P in "AB":
            d = SRCI[P]; rows = d["rows"]
            Ee = np.hstack([Call[rows], -Cr[rows]])
            v = np.einsum("ij,jk,ik->i", Ee[48:], self.R0, Ee[48:])
            gte = np.array([d["kap"][i]**2 * Ee[i] @ self.Mj[P][i % 16] @ Ee[i] for i in range(48)])
            out[P] = dict(E=np.sqrt((v.sum() + gte.sum()) / d["SST"]), Vpart=np.sqrt(v.sum() / d["SST"]), gate_r=np.sqrt(gte[:16].sum() / d["SST"]), gate_z=np.sqrt(gte[16:32].sum() / d["SST"]), gate_n=np.sqrt(gte[32:].sum() / d["SST"]), per_gate=gte, Vrows=np.sqrt(v))
        return out
def bias_fit(Fr, Cr):
    sss = np.linalg.solve(I16 - F, g0)
    w = np.zeros(104)
    for P in "AB":
        d = SRCI[P]; rows = d["rows"]
        w[rows[:48]] = d["kap"] * np.sqrt(np.tile(np.diag(d["Qxi"]), 3)) / np.sqrt(d["SST"]); w[rows[48:]] = 1 / np.sqrt(d["SST"])
    Cw = Call * w[:, None]; Crw = Cr * w[:, None]
    dd = Fr.shape[0]
    Qr = dlyap(Fr.T, Crw.T @ Crw)
    rhs = Crw.T @ Cw
    Y = np.linalg.solve(np.eye(dd * 16) - np.kron(F.T, Fr.T), rhs.reshape(-1, order="F")).reshape(dd, 16, order="F")
    qt = np.linalg.solve(Qr, Y @ sss)
    Qs = dlyap(F.T, Cw.T @ Cw)
    trans = sss @ Qs @ sss - 2 * qt @ Y @ sss + qt @ Qr @ qt
    return qt, sss, trans
def build_from(Fr, Gr, Cr, qt, sss, Rqq=None, H=44, eps=None):
    d = Fr.shape[0]
    gr = (np.eye(d) - Fr) @ qt
    offs = Call @ sss - Cr @ qt
    if eps is None:
        sq = np.sqrt(np.diag(Rqq)).max() if Rqq is not None else 1.0
        eps = 2e-4 / max(sq, np.abs(qt).max())
    W_ih = np.zeros((3 * H, 8)); W_hh = np.zeros((3 * H, H)); b_ih = np.zeros(3 * H); b_hh = np.zeros(3 * H); V = np.zeros((8, H)); c = np.zeros(8)
    Pidx = np.arange(d)
    b_ih[Pidx] = 40.0; b_ih[H + Pidx] = -40.0
    W_ih[2 * H + Pidx] = eps * Gr; b_ih[2 * H + Pidx] = eps * gr
    W_hh[np.ix_(2 * H + Pidx, Pidx)] = Fr
    off = d
    for sname in "AB":
        sd = bd.SRC[sname]; N = sd["N"]; rows = SRCI[sname]["rows"]
        idx = off + np.arange(16)
        for g in range(3):
            rr = g * H + idx; rd = rows[g * 16:(g + 1) * 16]
            W_ih[rr] = sd["Wi"][g][N]
            W_hh[np.ix_(rr, Pidx)] = Cr[rd] / eps
            W_hh[np.ix_(rr, idx)] = sd["Wh"][g][np.ix_(N, N)]
            b_ih[rr] = sd["bi"][g][N]; b_hh[rr] = sd["bh"][g][N] + offs[rd]
        o = np.arange(4) + (0 if sname == "A" else 4); rd = rows[48:]
        V[np.ix_(o, Pidx)] = Cr[rd] / eps; V[np.ix_(o, idx)] = sd["V"][:, N]; c[o] = sd["c"] + offs[rd]
        off += 16
    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c), dict(eps=eps, offs=offs, gr=gr)

def enns_Q_bal(lam=1.0, static=False):
    Qw = np.zeros((16, 16))
    for P in "AB":
        d = SRCI[P]; C = Call[d["rows"]]; sc = (lam if P == "A" else 1.0) / d["SST"]
        CV = C[48:]
        Qw += sc * dlyap(F.T, CV.T @ CV)
        for i in range(48):
            j = i % 16
            if static:
                Qw += sc * d["kap"][i]**2 * d["Qxi"][j, j] * dlyap(F.T, np.outer(C[i], C[i]))
            else:
                Aa = np.zeros((32, 32)); Aa[:16, :16] = F; Aa[16:, 16:] = d["Jbar"]; Aa[16 + j, :16] = C[i]
                Ca = np.hstack([np.zeros((4, 16)), d["VN"]])
                Qa = dlyap(Aa.T, Ca.T @ Ca)
                Qw += sc * d["kap"][i]**2 * Qa[:16, :16]
    return (Qw + Qw.T) / 2
class Model2(Model):
    def set_trans(self, qstar, sss, T=256.0):
        Fa = sla.block_diag(F, self.Fr)
        w0 = np.concatenate([sss, qstar])
        D = dlyap(Fa, np.outer(w0, w0))
        Dm = [D]
        for m in range(1, self.M + 1): Dm.append(Dm[-1] @ Fa.T)
        Dm = np.array(Dm); Dsym = Dm[1:] + np.transpose(Dm[1:], (0, 2, 1))
        self.D = D; self.T = T; self.Dg = {}
        for P in "AB":
            gam = gammas(P, self.M)
            self.Dg[P] = [gam[0, j] * D + np.tensordot(gam[1:, j], Dsym, axes=(0, 0)) for j in range(16)]
    def refit_trans(self):
        Cr = np.zeros((104, self.d)); R0e = self.R0 + self.D / self.T
        for P in "AB":
            rows = SRCI[P]["rows"]
            for i in range(48):
                Mm = self.Mj[P][i % 16] + self.Dg[P][i % 16] / self.T
                Cr[rows[i]] = np.linalg.solve(Mm[16:, 16:], Mm[16:, :16] @ Call[rows[i]])
            Cr[rows[48:]] = np.linalg.solve(R0e[16:, 16:], R0e[16:, :16] @ Call[rows[48:]].T).T
        return Cr
    def predict_total(self, Cr):
        st = self.predict(Cr); out = {}
        for P in "AB":
            d = SRCI[P]; rows = d["rows"]
            Ee = np.hstack([Call[rows], -Cr[rows]])
            v = np.einsum("ij,jk,ik->i", Ee[48:], self.D, Ee[48:]).sum()
            gte = sum(d["kap"][i]**2 * Ee[i] @ self.Dg[P][i % 16] @ Ee[i] for i in range(48))
            tr = (v + gte) / d["SST"] / self.T
            out[P] = dict(E_stat=st[P]["E"], E_total=np.sqrt(st[P]["E"]**2 + tr), E_trans=np.sqrt(tr), Vrows=st[P]["Vrows"])
        return out
def design(Pm, Qm, d=12, iters=4, refit=True, verbose=False):
    Tr, Tl, sv = bt_PQ(Pm, Qm, d)
    Fr = Tl @ F @ Tr; Gr = Tl @ G
    mdl = Model2(Fr, Gr)
    sss = np.linalg.solve(I16 - F, g0)
    Cr = Call @ Tr
    qt, _, _ = bias_fit(Fr, Cr)
    mdl.set_trans(qt, sss)
    if refit:
        for it in range(iters):
            Cr = mdl.refit_trans()
            qt, _, _ = bias_fit(Fr, Cr)
            mdl.set_trans(qt, sss)
            if verbose:
                pt = mdl.predict_total(Cr); print("   iter", it, {P: (round(pt[P]["E_stat"], 4), round(pt[P]["E_trans"], 4)) for P in "AB"})
    return dict(Fr=Fr, Gr=Gr, Cr=Cr, qt=qt, sss=sss, mdl=mdl, sv=sv, Tr=Tr, Tl=Tl, pred=mdl.predict_total(Cr))
