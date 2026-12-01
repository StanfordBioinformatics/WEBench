# WHY: Obtain a feasible activation-region assignment by MILP on a weight-defined
# high-cap region. No pointwise forward evaluation or EXECUTE-based fitting is used.
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import pickle, numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, vstack
with open('/work/paired_model.pkl','rb') as f:m=pickle.load(f)
node=next(n for n in m['nodes'] if n['layer']==1 and n['k']==105)
row=np.zeros(len(m['gap']));row[node['var']]=-1.
threshold=0.995*node['U']/node['S']
A=vstack([m['A'],csr_matrix(row.reshape(1,-1))],format='csr')
rhs=np.r_[m['rhs'],-threshold]
res=milp(np.zeros_like(m['gap']),integrality=m['integrality'],
         bounds=Bounds(m['lb'],m['ub']),constraints=LinearConstraint(A,-np.inf,rhs),
         options={'time_limit':120.,'disp':True,'threads':2,'mip_heuristic_effort':0.8})
print('Status',res.status,res.message)
if res.x is not None:
    print('Solver gap expression',m['gap']@res.x)
    with open('/work/seed_result.pkl','wb') as f:pickle.dump(res,f)
    np.save('/work/seed_candidate.npy',np.clip(res.x[:16],-1,1).reshape(1,16))
    print('Saved feasible MILP seed.')
