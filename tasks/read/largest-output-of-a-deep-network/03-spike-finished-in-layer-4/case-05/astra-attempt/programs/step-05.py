# WHY: Solve the saved global ReLU MILP in a fresh process and retain its optimum and witness.
import numpy as np, pickle, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix
m=pickle.load(open("/work/milp_model.pkl","rb"))
start=time.time()
res=milp(m["c"],integrality=m["integrality"],
         bounds=Bounds(m["lb"],m["ub"]),
         constraints=LinearConstraint(csr_matrix(m["A"]),m["L"],m["U"]),
         options={"time_limit":240,"mip_rel_gap":1e-11,"presolve":True,
                  "mip_feasibility_tolerance":1e-9,"threads":2,"disp":True})
print("elapsed",time.time()-start)
print(res)
if res.x is not None:
    print("candidate maximum",m["constant"]-res.fun)
    print("maximiser",repr(res.x[:12]))
    np.savez("/work/milp_result.npz",x=res.x,maximum=[m["constant"]-res.fun],
             upper=[m["constant"]-res.mip_dual_bound])
