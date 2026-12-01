# WHY: Debug the MILP call through the vendored HiGHS binding (print passModel/run statuses and solver log) using the saved region bounds; then, if it runs, report max of y_A - y_B over the region. MILP analysis only.
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np
import hl
from scipy.optimize._highspy import _core as hc
t0 = time.time()
D = pickle.load(open("/work/region_j106_t09.pkl", "rb"))
regions, st = D["regions"], D["st"]
md, st = hl.build(regions, mip=True, st=st, verbose=False)
print("cols", md.ncol, "rows", len(md.ri), "bins", int(md.integ.sum()))
print("col bounds ok:", bool(np.all(md.cl <= md.cu)), "nan in bounds:", bool(np.isnan(md.cl).any() or np.isnan(md.cu).any()))
rlo = np.array(md.rlo, float); rhi = np.array(md.rhi, float)
print("row bounds ok:", bool(np.all(rlo <= rhi)), "nan:", bool(np.isnan(rlo).any() or np.isnan(rhi).any()), "max |coef|:", max(np.abs(v).max() for v in md.rv if len(v)), "empty rows:", sum(1 for v in md.rv if len(v) == 0))
# manual construction with status prints
import scipy.sparse as sp
m = len(md.ri); n = md.ncol
lens = np.array([len(r) for r in md.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
A = sp.csr_matrix((np.concatenate(md.rv), np.concatenate(md.ri), indptr), shape=(m, n)).tocsc()
lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
lp.col_cost_ = hl.objective(n); lp.col_lower_ = md.cl.copy(); lp.col_upper_ = md.cu.copy()
lp.row_lower_ = rlo; lp.row_upper_ = rhi
lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
lp.sense_ = hc.ObjSense.kMaximize
try:
    lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in md.integ]
    print("integrality set, len", len(lp.integrality_))
except Exception as e:
    print("integrality ERR", type(e).__name__, e)
h = hc._Highs()
print("opt output_flag:", h.setOptionValue("output_flag", False))
print("opt time_limit:", h.setOptionValue("time_limit", 60.0))
print("opt gap:", h.setOptionValue("mip_rel_gap", 0.02))
print("opt threads:", h.setOptionValue("threads", 2))
print("passModel:", h.passModel(lp))
print("numcol", h.getNumCol(), "numrow", h.getNumRow())
s = h.run()
print("run:", s, "model status:", h.modelStatusToString(h.getModelStatus()))
info = h.getInfo()
print("obj %.6g  dual bound %.6g  gap %.4g  nodes %s  t=%.1f" % (info.objective_function_value, info.mip_dual_bound, info.mip_gap, info.mip_node_count, time.time() - t0))
sol = np.array(h.getSolution().col_value)
print("x:", np.round(sol[:16], 4))
np.save("/work/milp_x_j106_max.npy", np.clip(sol[:16], -1, 1))
