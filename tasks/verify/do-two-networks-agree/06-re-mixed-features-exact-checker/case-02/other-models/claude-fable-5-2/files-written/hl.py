
import numpy as np, scipy.sparse as sp, time, itertools
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
C = np.load("/work/canon.npz")
E1w, E1b, U1, L1lb = C["E1w"], C["E1b"], C["U1"], C["L1lb"]
c2, X2, G2A, G2B, U2, bump, pert = C["c2"], C["X2"], C["G2A"], C["G2B"], C["U2"], C["bump"], C["pert"]
c3, X3, G31, G32, U3 = C["c3"], C["X3"], C["G31"], C["G32"], C["U3"]
eta, theta = C["eta"], C["theta"]
K1, M2, M3 = 181, 200, 189
DLT = -(G2B - G2A)          # >= 0, nonzero only for perturbed groups
ispert = np.zeros(M2, bool); ispert[pert] = True
# column layout
OX, OG, OGA, OGB, OHA, OHB = 0, 16, 16 + K1, 16 + K1 + M2, 16 + K1 + 2 * M2, 16 + K1 + 2 * M2 + M3
NC = OHB + M3
def colGB(m): return OGB + m if ispert[m] else OGA + m

class Mdl:
    def __init__(self, ncol):
        self.ncol = ncol; self.ri = []; self.rv = []; self.rlo = []; self.rhi = []
        self.cl = np.full(ncol, -INF); self.cu = np.full(ncol, INF); self.integ = np.zeros(ncol, bool)
    def row(self, vec, lo, hi):
        nz = np.nonzero(vec)[0]
        self.ri.append(nz.astype(np.int32)); self.rv.append(vec[nz].astype(float)); self.rlo.append(lo); self.rhi.append(hi)
    def addcol(self, lo, hi, integer=False):
        self.cl = np.append(self.cl, lo); self.cu = np.append(self.cu, hi); self.integ = np.append(self.integ, integer); self.ncol += 1
        return self.ncol - 1
    def highs(self, mip=False, log=False):
        m = len(self.ri); n = self.ncol
        lens = np.array([len(r) for r in self.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
        A = sp.csr_matrix((np.concatenate(self.rv), np.concatenate(self.ri), indptr), shape=(m, n)).tocsc()
        lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
        lp.col_cost_ = np.zeros(n); lp.col_lower_ = self.cl.copy(); lp.col_upper_ = self.cu.copy()
        lp.row_lower_ = np.array(self.rlo, float); lp.row_upper_ = np.array(self.rhi, float)
        lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
        if mip: lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in self.integ]
        h = hc._Highs(); h.setOptionValue("output_flag", log); h.setOptionValue("threads", 2); h.passModel(lp)
        return h

def opt(h, n, cost, maximize):
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(cost, float))
    h.changeObjectiveSense(hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize)
    h.run()
    if h.getModelStatus() != hc.HighsModelStatus.kOptimal: return None
    return h.getInfo().objective_function_value

def vec(n=NC): return np.zeros(n)
def pre1(k):
    v = vec(); v[OX:OX + 16] = E1w[k]; return v, E1b[k]
def pre2(m, B=False):
    v = vec(); v[OX:OX + 16] = X2[m]; v[OG:OG + K1] = (G2B[m] if B else G2A[m]); return v, c2[m]
def pre3(n, B=False):
    v = vec(); v[OX:OX + 16] = X3[n]; v[OG:OG + K1] = G31[n]
    if not B: v[OGA:OGA + M2] = G32[n]
    else:
        for m in np.nonzero(G32[n])[0]: v[colGB(m)] += G32[n, m]
    return v, c3[n]

def add_unit(md, o, pv, p0, l, u, mip):
    # output column o = relu(pv.v + p0) with pre-activation bounds [l,u]
    if u <= 0:
        md.cl[o] = 0.0; md.cu[o] = 0.0; return 0
    r = -pv.copy(); r[o] += 1.0
    if l >= 0:
        md.row(r, p0, p0); md.cl[o] = 0.0; md.cu[o] = max(u, 0.0); return 1
    md.cl[o] = 0.0; md.cu[o] = u
    md.row(r, p0, INF)                                   # o >= pre
    if not mip:
        r2 = -u * pv.copy(); r2[o] += (u - l); md.row(r2, -INF, u * (p0 - l))   # triangle
    else:
        b = md.addcol(0.0, 1.0, True)
        r3 = np.zeros(md.ncol); r3[:len(r)] = r; r3[b] = -l; md.row(r3, -INF, p0 - l)    # o - pre - l*b <= -l
        r4 = np.zeros(md.ncol); r4[o] = 1.0; r4[b] = -u; md.row(r4, -INF, 0.0)           # o <= u*b
    return 2

def bounds_stage(md, exprs, cheap=None, log=None):
    # exprs: list of (vec, const); returns arrays lo, hi via LP (cheap: optional (lo,hi) interval prescreen)
    h = md.highs(); n = md.ncol
    lo = np.zeros(len(exprs)); hi = np.zeros(len(exprs)); nlp = 0
    for t, (v, c0) in enumerate(exprs):
        if cheap is not None and (cheap[0][t] >= 0 or cheap[1][t] <= 0):
            lo[t], hi[t] = cheap[0][t], cheap[1][t]; continue
        vv = np.zeros(n); vv[:len(v)] = v
        a = opt(h, n, vv, True); nlp += 1
        if a is None: return None
        hi[t] = a + c0
        if hi[t] <= 0:
            lo[t] = -1.0 if cheap is None else cheap[0][t]; continue
        b = opt(h, n, vv, False); nlp += 1
        lo[t] = b + c0
    return lo, hi, nlp

def interval(md, exprs):
    cl, cu = md.cl, md.cu
    lo = np.zeros(len(exprs)); hi = np.zeros(len(exprs))
    for t, (v, c0) in enumerate(exprs):
        nz = np.nonzero(v)[0]; a = v[nz]
        lo[t] = c0 + np.sum(np.where(a > 0, a * cl[nz], a * cu[nz])); hi[t] = c0 + np.sum(np.where(a > 0, a * cu[nz], a * cl[nz]))
    return lo, hi

def delta_lp(j, verbose=False):
    # best subset S and optimum of: max t s.t. t <= z_j (bump j, canonical), t <= sum_{k in S} DLT[j,k] e_k(x)
    ks = list(np.nonzero(DLT[j])[0]); best = (-1, None, None)
    for mm in range(1, len(ks) + 1):
        for S in itertools.combinations(ks, mm):
            md = Mdl(16 + K1 + 1); T = 16 + K1
            md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:16 + K1] = 0
            for k in range(K1):
                r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
            r = np.zeros(md.ncol); r[16:16 + K1] = G2A[j]; r[T] = -1; md.row(r, -c2[j], INF)      # c + G2A g - t >= 0
            r = np.zeros(md.ncol); rhs = 0.0
            for k in S: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
            r[T] = -1; md.row(r, -rhs, INF)
            h = md.highs(); cost = np.zeros(md.ncol); cost[T] = 1
            val = opt(h, md.ncol, cost, True)
            if val is not None and val > best[0]: best = (val, S, np.array(h.getSolution().col_value)[:16])
    return best

def region_rows(md, regions):
    # regions: list of (j, S, level): z_j >= level and sum_{k in S} DLT e_k >= level
    for (j, S, level) in regions:
        r = np.zeros(md.ncol); r[OG:OG + K1] = G2A[j]; md.row(r, level - c2[j], INF)
        if S is not None:
            r = np.zeros(md.ncol); rhs = 0.0
            for k in S: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
            md.row(r, level - rhs, INF)

def build(regions, extra_rows=None, mip=False, st=None, upto=3, verbose=True):
    """Tighten bounds layer by layer (if st None) and build LP relaxation / MILP. Returns (md, st)."""
    t0 = time.time()
    def base(mipflag):
        md = Mdl(NC); md.cl[:16] = -1; md.cu[:16] = 1
        md.cl[16:] = 0.0; md.cu[16:] = 0.0      # default: unused columns fixed at 0
        return md
    if st is None:
        st = {}
        # ---- layer 1 bounds: LP with exact convex relaxation (g >= relu) + region rows
        md = base(False); md.cu[OG:OG + K1] = U1
        for k in range(K1):
            pv, p0 = pre1(k); r = -pv; r[OG + k] = 1; md.row(r, p0, INF)
        region_rows(md, regions)
        if extra_rows: 
            for (r, lo, hi) in extra_rows: md.row(r, lo, hi)
        ex = [pre1(k) for k in range(K1)]
        h = md.highs(); lo = np.zeros(K1); hi = np.zeros(K1)
        for k in range(K1):
            a = opt(h, md.ncol, ex[k][0], True)
            if a is None: return None, None
            b = opt(h, md.ncol, ex[k][0], False); hi[k] = a + ex[k][1]; lo[k] = b + ex[k][1]
        st["l1"] = (np.maximum(lo, L1lb), np.minimum(hi, U1))
        if verbose: print("  L1: unstable %d on %d off %d  (%.1fs)" % (np.sum((lo < 0) & (hi > 0)), np.sum(lo >= 0), np.sum(hi <= 0), time.time() - t0))
    def lay1(md, mipflag):
        lo, hi = st["l1"]
        for k in range(K1):
            pv, p0 = pre1(k); add_unit(md, OG + k, pv, p0, lo[k], hi[k], mipflag)
    if "l2" not in st:
        md = base(False); lay1(md, False); region_rows(md, regions)
        if extra_rows:
            for (r, lo_, hi_) in extra_rows: md.row(r, lo_, hi_)
        exA = [pre2(m) for m in range(M2)]; exB = [pre2(m, True) for m in pert]
        cA = interval(md, exA); cB = interval(md, exB)
        rA = bounds_stage(md, exA, cA); rB = bounds_stage(md, exB, cB)
        st["l2A"] = (rA[0], rA[1]); loB = rA[0].copy(); hiB = rA[1].copy(); loB[pert] = rB[0]; hiB[pert] = rB[1]
        hiB = np.minimum(hiB, rA[1]); st["l2B"] = (loB, hiB); st["l2"] = True
        if verbose: print("  L2: A unstable %d on %d off %d | B(pert) unstable %d on %d off %d | LPs %d  (%.1fs)" % (np.sum((rA[0] < 0) & (rA[1] > 0)), np.sum(rA[0] >= 0), np.sum(rA[1] <= 0), np.sum((rB[0] < 0) & (rB[1] > 0)), np.sum(rB[0] >= 0), np.sum(rB[1] <= 0), rA[2] + rB[2], time.time() - t0))
    def lay2(md, mipflag):
        lo, hi = st["l2A"]
        for m in range(M2):
            pv, p0 = pre2(m); add_unit(md, OGA + m, pv, p0, lo[m], hi[m], mipflag)
        lo, hi = st["l2B"]
        for m in pert:
            pv, p0 = pre2(m, True); add_unit(md, OGB + m, pv, p0, lo[m], hi[m], mipflag)
    if upto >= 3 and "l3" not in st:
        md = base(False); lay1(md, False); lay2(md, False); region_rows(md, regions)
        if extra_rows:
            for (r, lo_, hi_) in extra_rows: md.row(r, lo_, hi_)
        exA = [pre3(n) for n in range(M3)]; exB = [pre3(n, True) for n in range(M3)]
        cA = interval(md, exA); cB = interval(md, exB)
        rA = bounds_stage(md, exA, cA); rB = bounds_stage(md, exB, cB)
        st["l3A"] = (rA[0], rA[1]); st["l3B"] = (rB[0], rB[1]); st["l3"] = True
        if verbose: print("  L3: A unstable %d on %d off %d | B unstable %d on %d off %d | LPs %d  (%.1fs)" % (np.sum((rA[0] < 0) & (rA[1] > 0)), np.sum(rA[0] >= 0), np.sum(rA[1] <= 0), np.sum((rB[0] < 0) & (rB[1] > 0)), np.sum(rB[0] >= 0), np.sum(rB[1] <= 0), rA[2] + rB[2], time.time() - t0))
    md = base(mip); lay1(md, mip); lay2(md, mip)
    if upto >= 3:
        lo, hi = st["l3A"]
        for n in range(M3):
            pv, p0 = pre3(n); pv2 = np.zeros(md.ncol); pv2[:NC] = pv; add_unit(md, OHA + n, pv2, p0, lo[n], hi[n], mip)
        lo, hi = st["l3B"]
        for n in range(M3):
            pv, p0 = pre3(n, True); pv2 = np.zeros(md.ncol); pv2[:NC] = pv; add_unit(md, OHB + n, pv2, p0, lo[n], hi[n], mip)
    region_rows(md, regions)
    if extra_rows:
        for (r, lo_, hi_) in extra_rows:
            rr = np.zeros(md.ncol); rr[:len(r)] = r; md.row(rr, lo_, hi_)
    return md, st

def objective(ncol):
    v = np.zeros(ncol)
    for m in pert:
        v[OGA + m] += eta[m]; v[OGB + m] -= eta[m]
    v[OHA:OHA + M3] += theta; v[OHB:OHB + M3] -= theta
    return v

def solve_mip(md, maximize, time_limit=60.0, gap=0.02, log=False, threads=2):
    h = md.highs(mip=True, log=log)
    h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", float(gap)); h.setOptionValue("threads", int(threads))
    val = None
    cost = objective(md.ncol)
    h.changeColsCost(md.ncol, np.arange(md.ncol, dtype=np.int32), cost)
    h.changeObjectiveSense(hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize)
    h.run()
    info = h.getInfo(); stt = h.modelStatusToString(h.getModelStatus())
    sol = np.array(h.getSolution().col_value)
    return dict(status=stt, obj=info.objective_function_value, bound=info.mip_dual_bound, x=sol[:16].copy() if len(sol) else None, sol=sol, nbin=int(md.integ.sum()))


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
