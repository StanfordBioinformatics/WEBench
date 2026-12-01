# WHY: Detect structural cancellation pairs and obtain domain-wide LP bounds from the convex ReLU envelope.
import numpy as np
from scipy.optimize import linprog
from collections import defaultdict
z=np.load('/work/source_weights.npz'); c=np.load('/work/canonical.npz')
C,D,R=c['C'],c['D'],c['R']; M=np.c_[C,D]
w=z['W3'].ravel(); T=c['T']; s=c['scale']; gid=c['gid']
for i in range(192):
    for j in range(i+1,192):
        if gid[i]==gid[j] and s[i]*s[j]>0:
            v=z['W2'][:,i]*abs(s[i])+z['W2'][:,j]*abs(s[j])
            print("positive clone pair",i,j,"outgoing residual nnz",np.count_nonzero(v),"max",max(abs(v)))
print("second layer output-weighted row cancellation:")
V=w[:,None]*M
for i in range(192):
    for j in range(i+1,192):
        if w[i]*w[j]<0:
            diff=V[i]+V[j]
            nnz=np.count_nonzero(diff)
            if nnz<=8: print(i,j,"residual nnz",nnz,"residual",[(int(k),diff[k]) for k in np.flatnonzero(diff)])
lo,hi=z['lo'],z['hi']
l=np.maximum(R[:,:12],0)@lo+np.minimum(R[:,:12],0)@hi+R[:,-1]
u=np.maximum(R[:,:12],0)@hi+np.minimum(R[:,:12],0)@lo+R[:,-1]
m=len(R); A=[]; b=[]
for k in range(m):
    row=np.zeros(12+m); row[:12]=R[k,:12]; row[12+k]=-1
    A.append(row); b.append(-R[k,-1])
    alpha=u[k]/(u[k]-l[k])
    row=np.zeros(12+m); row[:12]=-alpha*R[k,:12]; row[12+k]=1
    A.append(row); b.append(alpha*(R[k,-1]-l[k]))
bounds=list(zip(lo,hi))+list(zip(np.zeros(m),u))
obj=np.c_[D[:,:12],C]; lb=[];ub=[]
for j in range(192):
    a=linprog(obj[j],A_ub=A,b_ub=b,bounds=bounds,method='highs')
    b_=linprog(-obj[j],A_ub=A,b_ub=b,bounds=bounds,method='highs')
    assert a.success and b_.success
    lb.append(a.fun+D[j,-1]); ub.append(-b_.fun+D[j,-1])
lb=np.array(lb); ub=np.array(ub)
print("second LP always off",np.where(ub<=0)[0].tolist())
print("second LP always on",np.where(lb>=0)[0].tolist())
print("second upper sorted",sorted(enumerate(ub),key=lambda q:q[1])[:35])
print("second lower sorted",sorted(enumerate(lb),key=lambda q:-q[1])[:20])
np.savez('/work/relaxation.npz',A=np.array(A),b=np.array(b),bounds=np.array(bounds),l=l,u=u,lb2=lb,ub2=ub)
