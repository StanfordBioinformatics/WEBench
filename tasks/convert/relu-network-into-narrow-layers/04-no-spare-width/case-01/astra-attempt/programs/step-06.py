# WHY: Obtain witnesses on source activation boundaries using regional LPs; generate test inputs only.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz')
E=np.load('/work/algebra.npz')
B,Q,d=E['B'],E['Q'],E['d']
lo,hi=D['box_lo'],D['box_hi']
bounds=list(zip(lo,hi))+[(0,None)]
# Maximize normalized box-face margin, subject to a full first-layer region
# and one exact second-layer preactivation equality.
boxA=[]; boxb=[]
for i in range(3):
    row=np.zeros(4); row[i]=-1; row[3]=hi[i]-lo[i]
    boxA.append(row); boxb.append(-lo[i])
    row=np.zeros(4); row[i]=1; row[3]=hi[i]-lo[i]
    boxA.append(row); boxb.append(hi[i])
points=[]; labels=[]
for j in [0,1,2,3,4,5,6]:
    best=None
    for signs in E['regions']:
        P=B[:,:6]@(signs[:,None]*Q)+B[:,6:9]
        e=B[:,:6]@(signs*d)+B[:,9]
        Aub=np.vstack([np.c_[-signs[:,None]*Q,np.zeros(6)],boxA])
        bub=np.r_[signs*d,boxb]
        sol=linprog([0,0,0,-1],A_ub=Aub,b_ub=bub,
                    A_eq=[np.r_[P[j],0]],b_eq=[-e[j]],bounds=bounds,method='highs')
        if sol.success and (best is None or sol.fun<best.fun):
            best=sol
    assert best is not None
    points.append(best.x[:3]); labels.append("second hinge "+str(j))
sol=linprog([0,0,0,-1],A_ub=boxA,b_ub=boxb,
            A_eq=[np.r_[Q[2],0]],b_eq=[-d[2]],bounds=bounds,method='highs')
assert sol.success
points.append(sol.x[:3]); labels.append("first hinge w")
points=np.clip(np.array(points),lo,hi)
rng=np.random.default_rng(9182)
near=np.clip(points+1e-9*rng.normal(size=points.shape),lo,hi)
random=lo+(hi-lo)*rng.random((8,3))
np.save('/work/hinge_inputs.npy',points)
np.save('/work/near_hinge_inputs.npy',near)
np.save('/work/random_inputs.npy',random)
for label,p in zip(labels,points):
    print(label,p.tolist())
