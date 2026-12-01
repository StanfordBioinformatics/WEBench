# WHY: Optimize the discrepancy over a larger activation cell and inspect available solver APIs; no network is evaluated.
import numpy as np,pickle,time,warnings,importlib
from scipy.optimize import milp,Bounds,LinearConstraint
warnings.filterwarnings("ignore",message="Unrecognized options detected")
try:
    core=importlib.import_module("scipy.optimize._highspy._core")
    print("solver classes",[n for n in dir(core) if "Highs" in n])
except Exception as e:
    print("solver API inspection",repr(e))
m=pickle.load(open("/work/cell_7_0.pkl","rb"))
sign=-1
res=milp(-sign*m["out"],integrality=m["integrality"],
         bounds=Bounds(m["lb"],m["ub"]),constraints=LinearConstraint(m["A"],-np.inf,m["rhs"]),
         options={"time_limit":120.,"mip_rel_gap":.01,"presolve":True,"threads":2,
                  "objective_target":sign*m["const"]-1.02})
print("status",res.status,res.message)
if res.x is not None:
    gap=m["out"]@res.x+m["const"]
    print("solver discrepancy",gap,"dual bound",getattr(res,"mip_dual_bound",None))
    np.save("/work/large_cell_point.npy",res.x[:16][None,:])
pickle.dump(res,open("/work/large_cell_result.pkl","wb"))
