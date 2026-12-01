# WHY: Patch the HiGHS helper (set threads=2 on every instance so MILP runs succeed), then rerun the seeded surrogate MILPs (weight-only objective sum_m |mu_m|*Delta_m with same-sign units) for the top seeds, and save the best witnesses. LP/MILP analysis only.
import sys, time, pickle
src = open("/work/hl.py").read()
if 'h = hc._Highs(); h.setOptionValue("output_flag", log); h.passModel(lp)' in src:
    src = src.replace('h = hc._Highs(); h.setOptionValue("output_flag", log); h.passModel(lp)', 'h = hc._Highs(); h.setOptionValue("output_flag", log); h.setOptionValue("threads", 2); h.passModel(lp)')
    open("/work/hl.py", "w").write(src)
sys.path.insert(0, "/work")
import numpy as np, scipy.sparse as sp
import hl
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
t00 = time.time()
cands = pickle.load(open("/work/cands.pkl", "rb")); gmap = pickle.load(open("/work/gmap.pkl", "rb"))
K1 = 181; pert = list(hl.pert)
A2 = -hl.G2A; DLT = hl.DLT; c2 = hl.c2; E1w, E1b, U1, L1lb = hl.E1w, hl.E1b, hl.U1, hl.L1lb
TW = hl.theta[:, None] * hl.G32
mu = hl.eta + 0.5 * TW.sum(axis=0)
dstar = {}; Sbest = {}
for (potential, ds, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dstar[m] = ds / (c / c2[m]); Sbest[m] = tuple(int(k) for k in S)
Kof = {m: [int(k) for k in np.nonzero(DLT[m])[0]] for m in pert}
code = r'''
def solve(md, cost, maximize, mip, tl=10.0, gap=1e-3):
    m = len(md.ri); n = md.ncol
    lens = np.array([len(r) for r in md.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
    A = sp.csr_matrix((np.concatenate(md.rv), np.concatenate(md.ri), indptr), shape=(m, n)).tocsc()
    lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = np.asarray(cost, float); lp.col_lower_ = md.cl.copy(); lp.col_upper_ = md.cu.copy()
    lp.row_lower_ = np.array(md.rlo, float); lp.row_upper_ = np.array(md.rhi, float)
    lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
    lp.sense_ = hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize
    if mip: lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in md.integ]
    h = hc._Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 2); h.setOptionValue("time_limit", float(tl)); h.setOptionValue("mip_rel_gap", float(gap))
    h.passModel(lp); rs = h.run()
    info = h.getInfo(); sol = np.array(h.getSolution().col_value)
    return h.modelStatusToString(h.getModelStatus()), info.objective_function_value, sol, (info.mip_dual_bound if mip else None)
'''
exec(code)
if "def solve(md, cost" not in src:
    open("/work/hl.py", "a").write("\n" + code)

def base_model(j, rho):
    md = hl.Mdl(16 + K1); md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:] = 0; md.cu[16:] = U1
    for k in range(K1):
        r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
    r = np.zeros(md.ncol); r[16:16 + K1] = -A2[j]; md.row(r, rho * dstar[j] - c2[j], INF)
    r = np.zeros(md.ncol); rhs = 0.0
    for k in Sbest[j]: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
    md.row(r, rho * dstar[j] - rhs, INF)
    return md

def seeded(j, rho=0.5, lam=1.0, tl=6.0):
    s = 1.0 if mu[j] > 0 else -1.0
    md = base_model(j, rho); h = md.highs(); n = md.ncol
    lo = np.zeros(K1); hi = np.zeros(K1)
    for k in range(K1):
        v = np.zeros(n); v[:16] = E1w[k]
        a = hl.opt(h, n, v, True)
        if a is None: return None
        b = hl.opt(h, n, v, False); hi[k] = a + E1b[k]; lo[k] = b + E1b[k]
    hi = np.minimum(hi, U1); lo = np.maximum(lo, L1lb); hip = np.maximum(hi, 0)
    on_possible = []
    for m in pert:
        v = np.zeros(n); v[16:16 + K1] = -A2[m]
        a = hl.opt(h, n, v, True)
        if a is not None and a + c2[m] > 1e-9: on_possible.append(m)
    posu = [m for m in on_possible if s * mu[m] > 0]; negu = [m for m in on_possible if s * mu[m] < 0]
    md = base_model(j, rho); md.cu[16:16 + K1] = hip
    rcol = {}
    Kc = sorted(set(k for m in posu for k in Kof[m]))
    for k in Kc:
        if hi[k] <= 0: continue
        rc = md.addcol(0.0, hi[k]); rcol[k] = rc
        if lo[k] >= 0:
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; md.row(r, -INF, E1b[k])
        else:
            bc = md.addcol(0.0, 1.0, True)
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; r[bc] = -lo[k]; md.row(r, -INF, E1b[k] - lo[k])
            r = np.zeros(md.ncol); r[rc] = 1; r[bc] = -hi[k]; md.row(r, -INF, 0.0)
    tcol = {}
    for m in posu:
        T = dstar[m]; tc = md.addcol(0.0, T); oc = md.addcol(0.0, 1.0, True); tcol[m] = (tc, oc)
        M = T - (c2[m] - float(A2[m] @ hip))
        r = np.zeros(md.ncol); r[tc] = 1; r[16:16 + K1] = A2[m]; r[oc] = M; md.row(r, -INF, c2[m] + M)
        r = np.zeros(md.ncol); r[tc] = 1; r[oc] = -T; md.row(r, -INF, 0.0)
        r = np.zeros(md.ncol); r[tc] = 1
        for k in Kof[m]:
            if k in rcol: r[rcol[k]] -= DLT[m, k]
        md.row(r, -INF, 0.0)
    cost = np.zeros(md.ncol)
    for m in posu: cost[tcol[m][0]] = abs(mu[m])
    for m in negu: cost[16:16 + K1] -= lam * abs(mu[m]) * DLT[m]
    st, obj, sol, bnd = solve(md, cost, True, True, tl=tl)
    if len(sol) == 0 or not np.isfinite(obj): return dict(j=j, s=s, obj=float('nan'), status=st, x=None)
    tv = {m: sol[tcol[m][0]] for m in posu}
    gain = sum(abs(mu[m]) * tv[m] for m in posu); pen = float(sum(abs(mu[m]) * (DLT[m] @ sol[16:16 + K1]) for m in negu))
    return dict(j=j, s=s, obj=obj, bound=bnd, gain=gain, pen=pen, x=sol[:16].copy(), status=st, nposs=len(on_possible), npos=len(posu), nneg=len(negu), tv={m: v for m, v in tv.items() if v > 1e-9}, nbin=int(md.integ.sum()))

order = sorted(pert, key=lambda m: -abs(mu[m] * dstar[m]))
results = []
for idx, j in enumerate(order[:14]):
    if time.time() - t00 > 170: break
    r = seeded(j, 0.5, 1.0, tl=6.0)
    if r is None or r["x"] is None:
        print("seed g%d: no solution (%s)" % (j, None if r is None else r["status"])); continue
    results.append(r)
    print("seed g%d s=%+d: obj %.3f (bound %.3f) gain %.3f pen %.3f | single mu*D=%.3f | on-possible %d bins %d | active units %d: %s | %s | t=%.0f" % (j, r["s"], r["obj"], r["bound"], r["gain"], r["pen"], abs(mu[j]) * dstar[j], r["nposs"], r["nbin"], len(r["tv"]), {m: round(abs(mu[m]) * v, 2) for m, v in r["tv"].items()}, r["status"], time.time() - t00))
pickle.dump(results, open("/work/seeded_results.pkl", "wb"))
print("n results", len(results), "time %.0f" % (time.time() - t00))
