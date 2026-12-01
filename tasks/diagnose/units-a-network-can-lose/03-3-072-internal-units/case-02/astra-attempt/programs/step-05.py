# WHY: Bound second-layer preactivations over the entire box using a shared convex relaxation of first-layer ReLUs.
import numpy as np, scipy.sparse as sp
from scipy.optimize import linprog
import time
z=np.load("/work/weights.npz"); r=np.load("/work/reduced.npz"); bs=np.load("/work/basis.npz")
fac=r["factors"][bs["reps"]]
G=bs["Pn"]*np.sign(fac)[:,None]
D=r["C"]/abs(fac)[None,:]; L=r["L"]; lo=z["lo"]; hi=z["hi"]
l=np.maximum(G[:,:12],0)@lo+np.minimum(G[:,:12],0)@hi+G[:,-1]
u=np.maximum(G[:,:12],0)@hi+np.minimum(G[:,:12],0)@lo+G[:,-1]
alpha=u/(u-l); m=len(l)
A=sp.vstack([sp.hstack([sp.csr_matrix(G[:,:12]),-sp.eye(m)]),
             sp.hstack([sp.csr_matrix(-alpha[:,None]*G[:,:12]),sp.eye(m)])]).tocsr()
b=np.r_[-G[:,-1],alpha*(G[:,-1]-l)]
bounds=list(zip(lo,hi))+list(zip(np.zeros(m),u))
idx=np.unique(np.r_[bs["special"], np.arange(0,1536,32)])
lower=np.full(1536,np.nan); upper=lower.copy()
t=time.time()
for j in idx:
    obj=np.r_[L[j,:12],D[j]]
    mn=linprog(obj,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    mx=linprog(-obj,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    assert mn.success and mx.success
    lower[j]=mn.fun+L[j,-1]; upper[j]=-mx.fun+L[j,-1]
print("elapsed",time.time()-t)
print("special bounds",[(int(j),float(lower[j]),float(upper[j])) for j in bs["special"]])
print("other sampled bounds",[(int(j),round(lower[j],4),round(upper[j],4)) for j in idx if j not in bs["special"]])
np.savez("/work/lp_basis.npz",G=G,D=D,L=L,l=l,u=u)
sp.save_npz("/work/lp_A.npz",A)
np.savez("/work/lp_bounds.npz",b=b,lower=lower,upper=upper)
