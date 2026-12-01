# WHY: Obtain rigorous-domain LP relaxation bounds and inspect weighted row differences for possible silent pairs.
import numpy as np
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
T=K['T']; C=K['C']; E=K['E']; m=len(T)
a=T[:,:12]; b=T[:,-1]; l=K['tl']; u=K['tu']
alpha=u/(u-l)
Aub=np.vstack([np.c_[a,-np.eye(m)],np.c_[-alpha[:,None]*a,np.eye(m)]])
bub=np.r_[-b,alpha*(b-l)]
bounds=list(zip(D['lo'],D['hi']))+list(zip(np.zeros(m),u))
lb=[]; ub=[]
for j in range(192):
    obj=np.r_[E[j,:12],C[j]]
    rlo=linprog(obj,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    rhi=linprog(-obj,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    assert rlo.success and rhi.success
    lb.append(rlo.fun+E[j,-1]); ub.append(-rhi.fun+E[j,-1])
lb=np.array(lb); ub=np.array(ub)
print('LP dead',[(int(i),float(ub[i])) for i in np.flatnonzero(ub<=0)])
print('LP always active',[(int(i),float(lb[i])) for i in np.flatnonzero(lb>=0)])
print('smallest upper bounds',sorted(enumerate(ub),key=lambda p:p[1])[:30])
q=D['W3'][0]; R=np.c_[C,E]; results=[]
for i in range(192):
    for j in range(i+1,192):
        if q[i]*q[j]>=0: continue
        diff=q[i]*R[i]+q[j]*R[j]
        results.append((np.linalg.norm(diff)/(np.linalg.norm(q[i]*R[i])+np.linalg.norm(q[j]*R[j])),
                        np.count_nonzero(diff[:m]),i,j,np.max(abs(diff))))
print('closest weighted pairs',sorted(results)[:30])
np.savez('/work/lp_bounds.npz',L=lb,U=ub,Aub=Aub,bub=bub)
