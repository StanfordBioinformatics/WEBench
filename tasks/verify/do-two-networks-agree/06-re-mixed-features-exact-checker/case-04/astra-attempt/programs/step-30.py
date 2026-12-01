# WHY: Bound and optimize the exact output difference over a solver-selected activation region, not at a fixed input.
import pickle,numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open('/work/region_milp_matrix.pkl','rb'))
r=pickle.load(open('/work/region_model.pkl','rb'))
ph=np.load('/work/first_phases.npy')
lo=m['lbs'].copy();hi=m['ubs'].copy()
idx=r['dim']
for k in range(r['n1']):
    if r['l1'][k]<0<r['u1'][k]:
        assert m['integ'][idx]==1
        lo[idx]=hi[idx]=ph[k];idx+=1
t=time.time()
res=milp(m['obj'],integrality=m['integ'],bounds=Bounds(lo,hi),
         constraints=LinearConstraint(m['mat'],m['rl'],m['ru']),
         options={'time_limit':120.,'mip_rel_gap':0.02,'disp':True})
print('elapsed',time.time()-t,'status',res.status,res.message,'objective',res.fun)
pickle.dump(res,open('/work/branch_solution.pkl','wb'))
pickle.dump(dict(lo=lo,hi=hi),open('/work/branch_bounds.pkl','wb'))
if res.x is not None:
    np.save('/work/branch_point.npy',res.x[:16][None,:])
    print('solver witness input',res.x[:16].tolist())
