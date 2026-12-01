# WHY: Extend the reduction code: transient-aware readout refit (adds the deterministic bias start-up response, averaged over T=256, to the analytic second moments), consistent prediction of total surrogate error, and an A-vs-B weight balance factor evaluated on the analytic surrogate only. Build candidates. No network is run here.
add = r'''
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
'''
src_code = open("/work/red.py").read()
if "class Model2" not in src_code:
    open("/work/red.py", "a").write(add)
import sys; sys.path.insert(0, "/work")
import numpy as np, scipy.linalg as sla, time
import builder as bd, red
np.set_printoptions(linewidth=220, precision=4, suppress=True)
t0 = time.time()
F, G, g0, Call = red.F, red.G, red.g0, red.Call
Pc = red.statcov(F, G); sss = np.linalg.solve(np.eye(16) - F, g0)
PB = Pc + sla.solve_discrete_lyapunov(F, np.outer(sss, sss)) / 256.0
def line(label, ds):
    p = ds["pred"]
    print("%-30s A: stat %.4f trans %.4f total %.4f | B: stat %.4f trans %.4f total %.4f | max|eig Fr| %.4f max|offs| %.3f" % (label, p["A"]["E_stat"], p["A"]["E_trans"], p["A"]["E_total"], p["B"]["E_stat"], p["B"]["E_trans"], p["B"]["E_total"], np.abs(np.linalg.eigvals(ds["Fr"])).max(), np.abs(Call @ ds["sss"] - ds["Cr"] @ ds["qt"]).max()))
print("--- Enns (frequency-weighted) BT, lambda = weight on A")
designs = {}
for lam in (1.0, 2.0, 3.0, 5.0):
    Qw = red.enns_Q_bal(lam)
    ds0 = red.design(PB, Qw, refit=False); line("enns lam=%g C*Tr" % lam, ds0)
    ds = red.design(PB, Qw, verbose=(lam == 1.0)); line("enns lam=%g refit" % lam, ds)
    designs[("enns", lam, False)] = ds0; designs[("enns", lam, True)] = ds
print("--- static-weighted BT")
for lam in (1.0, 2.0, 3.0, 5.0):
    Qw = red.enns_Q_bal(lam, static=True)
    ds = red.design(PB, Qw); line("static lam=%g refit" % lam, ds)
    designs[("static", lam, True)] = ds
def save_design(name, ds):
    w, info = red.build_from(ds["Fr"], ds["Gr"], ds["Cr"], ds["qt"], ds["sss"], Rqq=ds["mdl"].R0[16:, 16:])
    bd.save("/work/%s.npz" % name, w)
    np.savez("/work/%s_design.npz" % name, Fr=ds["Fr"], Gr=ds["Gr"], Cr=ds["Cr"], qt=ds["qt"], sss=ds["sss"])
    print("saved", name, "eps %.3g max|W_hh| %.3g max|V| %.3g" % (info["eps"], np.abs(w["W_hh"]).max(), np.abs(w["V"]).max()))
save_design("cand_e1", designs[("enns", 1.0, True)])
save_design("cand_e1_norefit", designs[("enns", 1.0, False)])
save_design("cand_s1", designs[("static", 1.0, True)])
save_design("cand_e2", designs[("enns", 2.0, True)])
save_design("cand_s2", designs[("static", 2.0, True)])
print("time %.1f s" % (time.time() - t0))
