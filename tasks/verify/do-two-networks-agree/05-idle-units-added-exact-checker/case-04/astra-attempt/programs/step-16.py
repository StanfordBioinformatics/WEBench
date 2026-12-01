# WHY: Solve the already-built activation-cell MILP in a fresh solver process, avoiding the earlier initialization error.
import numpy as np,pickle,time
from scipy import sparse
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open("/work/cell_0_0.pkl","rb"))
sign=1;target=1.25
A=sparse.vstack([m["A"],sparse.csr_matrix((-sign*m["out"])[None,:])],format="csc")
rhs=np.r_[m["rhs"],sign*m["const"]-target]
tic=time.time()
res=milp(np.zeros(len(m["out"])),integrality=m["integrality"],
         bounds=Bounds(m["lb"],m["ub"]),constraints=LinearConstraint(A,-np.inf,rhs),
         options={"time_limit":120.,"mip_rel_gap":0.,"presolve":True,"threads":2,"disp":True})
print("seconds",time.time()-tic,"status",res.status,res.message)
if res.x is not None:
    print("solver discrepancy",m["out"]@res.x+m["const"])
    print("witness",res.x[:16])
    np.save("/work/cell_witness.npy",res.x[:16][None,:])
pickle.dump(res,open("/work/cell_result.pkl","wb"))
