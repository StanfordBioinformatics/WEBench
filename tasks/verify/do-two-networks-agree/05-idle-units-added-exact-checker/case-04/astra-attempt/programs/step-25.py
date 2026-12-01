# WHY: Optimize the strengthened whole-box MILP with a solver-derived feasible warm start.
import numpy as np,pickle,time
import scipy.optimize._highspy._core as h
m=pickle.load(open("/work/global_strong.pkl","rb"))
A=m["A"].tocsc();nr,nc=A.shape
lp=h.HighsLp()
lp.num_col_=nc;lp.num_row_=nr
lp.col_cost_=-m["out"];lp.offset_=-m["const"]
lp.col_lower_=m["lb"];lp.col_upper_=m["ub"]
lp.row_lower_=np.full(nr,-np.inf);lp.row_upper_=m["rhs"]
lp.integrality_=[h.HighsVarType.kInteger if v else h.HighsVarType.kContinuous for v in m["integrality"]]
mat=h.HighsSparseMatrix()
mat.num_col_=nc;mat.num_row_=nr;mat.format_=h.MatrixFormat.kColwise
mat.start_=A.indptr.astype(np.int32);mat.index_=A.indices.astype(np.int32);mat.value_=A.data
lp.a_matrix_=mat
solver=h._Highs()
for k,v in {"threads":2,"time_limit":180.,"mip_rel_gap":.01,
            "objective_target":-1.02,"mip_heuristic_effort":.5,
            "output_flag":True}.items():
    print("option",k,solver.setOptionValue(k,v))
print("pass",solver.passModel(lp))
start=h.HighsSolution();start.col_value=m["warm"];start.value_valid=True
print("warm",solver.setSolution(start))
t=time.time();print("run",solver.run(),"seconds",time.time()-t)
info=solver.getInfo();sol=solver.getSolution()
print("model status",solver.getModelStatus(),"solution valid",sol.value_valid)
print("objective",info.objective_function_value,"nodes",info.mip_node_count,"dual",info.mip_dual_bound)
if sol.value_valid:
    v=np.array(sol.col_value)
    np.save("/work/global_mip_point.npy",v[:16][None,:])
    np.save("/work/global_mip_primal.npy",v)
