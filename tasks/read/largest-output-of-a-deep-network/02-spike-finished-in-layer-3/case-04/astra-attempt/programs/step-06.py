# WHY: Solve the saved full-domain MILP in a fresh solver process; no network evaluation.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csc_matrix
Q=np.load("/work/optimization_model.npz")
res=milp(Q["obj"],integrality=Q["integrality"],
         bounds=Bounds(Q["lb"],Q["ub"]),
         constraints=LinearConstraint(csc_matrix(Q["A"]),-np.inf,Q["b"]),
         options={"time_limit":240., "mip_rel_gap":0., "disp":True,
                  "mip_feasibility_tolerance":1e-9,"threads":2})
print("MILP result:",res)
if res.x is not None:
    val=-res.fun+float(Q["c0"])
    print("Maximum candidate:",repr(val))
    print("Maximiser witness:",repr(res.x[:12]))
    np.savez("/work/milp_result.npz",solution=res.x,objective=res.fun,
             maximum=val,dual_bound=getattr(res,"mip_dual_bound",np.nan))
