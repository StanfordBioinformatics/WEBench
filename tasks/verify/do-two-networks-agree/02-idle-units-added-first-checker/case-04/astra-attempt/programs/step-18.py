# WHY: Retry the same formal MILP with different solver settings; no candidates are scored by sampled behavior.
import sys,time,numpy as np
sys.path.insert(0,"/work")
from common_model import common_model
from scipy.optimize import milp
c,integ,bnd,cons,zinfo=common_model(sign=-1,threshold=1.1)
t0=time.time()
res=milp(c,integrality=integ,bounds=bnd,constraints=cons,
         options={"time_limit":90.,"presolve":False,"mip_rel_gap":0.1,
                  "disp":True,"mip_heuristic_effort":0.8})
print("status",res.status,res.message,"elapsed",time.time()-t0)
print("objective",res.fun,"dual bound",getattr(res,"mip_dual_bound",None),
      "nodes",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/common_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/common_solution.npy",res.x)
    print("Saved solver witness",res.x[:16])
