# WHY: Derive sound global LP bounds on second-layer preactivations, not point evaluations.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz')
B,E,T=R['base'],R['E'],R['T']
lo,hi=D['lo'],D['hi']
l=np.maximum(B[:,:12],0)@lo+np.minimum(B[:,:12],0)@hi+B[:,-1]
u=np.maximum(B[:,:12],0)@hi+np.minimum(B[:,:12],0)@lo+B[:,-1]
m=len(B)
aub=np.zeros((2*m,12+m)); bub=np.zeros(2*m)
aub[:m,:12]=B[:,:12]; aub[:m,12:]=-np.eye(m); bub[:m]=-B[:,-1]
s=u/(u-l)
aub[m:,:12]=-s[:,None]*B[:,:12]; aub[m:,12:]=np.eye(m)
bub[m:]=s*(B[:,-1]-l)
bounds=list(zip(lo,hi))+list(zip(np.zeros(m),np.maximum(0,u)))
lb=[]; ub=[]
for j in range(192):
    c=np.r_[T[j,:12],E[j]]
    mn=linprog(c,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
    mx=linprog(-c,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
    assert mn.success and mx.success
    lb.append(mn.fun+T[j,-1]); ub.append(-mx.fun+T[j,-1])
lb=np.array(lb); ub=np.array(ub)
print('LP dead',np.flatnonzero(ub<=0).tolist())
print('LP always on',np.flatnonzero(lb>=0).tolist())
print('bounds and b2:')
for j in range(192):
    print(j,round(lb[j],4),round(ub[j],4),D['b2'][j])
np.savez('/work/lp_relax.npz',Aub=aub,bub=bub,lower=l,upper=u,bounds=np.array(bounds),lb=lb,ub=ub)
