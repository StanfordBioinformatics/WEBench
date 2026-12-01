# WHY: Find a jointly feasible activation region using the full ReLU MILP, with no selected input or output-based fitting.
import pickle,numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open('/work/region_milp_matrix.pkl','rb'))
t=time.time()
r=milp(np.zeros_like(m['obj']),integrality=m['integ'],
       bounds=Bounds(m['lbs'],m['ubs']),
       constraints=LinearConstraint(m['mat'],m['rl'],m['ru']),
       options={'time_limit':120.,'disp':True})
print('elapsed',time.time()-t,'status',r.status,r.message)
print('solver objective',r.fun)
pickle.dump(r,open('/work/region_feasible.pkl','wb'))
if r.x is not None:
    np.save('/work/region_feasible_point.npy',r.x[:16][None,:])
    print('feasible input from MILP',r.x[:16].tolist())
