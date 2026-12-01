# WHY: Optimize the full ReLU MILP over an activation cell to obtain solver witnesses and mathematical objective bounds.
import numpy as np,pickle,time,warnings
from scipy.optimize import milp,Bounds,LinearConstraint
warnings.filterwarnings("ignore",message="Unrecognized options detected")
m=pickle.load(open("/work/cell_0_0.pkl","rb"))
xs=[];records=[]
for sign in (1,-1):
    t=time.time()
    res=milp(-sign*m["out"],integrality=m["integrality"],
             bounds=Bounds(m["lb"],m["ub"]),
             constraints=LinearConstraint(m["A"],-np.inf,m["rhs"]),
             options={"time_limit":30.,"mip_rel_gap":.01,"presolve":True,"threads":2})
    print("sign",sign,"seconds",time.time()-t,"status",res.status,res.message)
    if res.x is not None:
        gap=m["out"]@res.x+m["const"]
        print("solver discrepancy",gap,"MIP bound",getattr(res,"mip_dual_bound",None))
        xs.append(res.x[:16]);records.append((sign,gap,res))
if xs:np.save("/work/cell_opt_points.npy",np.array(xs))
pickle.dump(records,open("/work/cell_opt_records.pkl","wb"))
