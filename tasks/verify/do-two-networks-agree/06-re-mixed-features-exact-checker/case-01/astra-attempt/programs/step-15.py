# WHY: Search the full paired activation-region model for feasibility of a gap >= 1.1,
# rather than maximizing a loose global relaxation objective.
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import pickle, numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import vstack, csr_matrix
with open('/work/paired_model.pkl','rb') as f: m=pickle.load(f)
A=vstack([m['A'],csr_matrix(-m['gap'].reshape(1,-1))],format='csr')
rhs=np.r_[m['rhs'],-1.1]
res=milp(np.zeros_like(m['gap']),integrality=m['integrality'],
         bounds=Bounds(m['lb'],m['ub']),constraints=LinearConstraint(A,-np.inf,rhs),
         options={'time_limit':150.,'disp':True,'threads':2,
                  'mip_heuristic_effort':0.8})
print('Status',res.status,res.message)
if res.x is not None:
    print('MILP gap variable objective',m['gap']@res.x)
    np.save('/work/milp_candidate.npy',np.clip(res.x[:16],-1,1).reshape(1,16))
    with open('/work/milp_result.pkl','wb') as f:pickle.dump(res,f)
    print('Saved solver witness.')
