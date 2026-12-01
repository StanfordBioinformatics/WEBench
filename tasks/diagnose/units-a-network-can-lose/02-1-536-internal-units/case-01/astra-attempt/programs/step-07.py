# WHY: Bound every second-layer preactivation over the entire box using an LP relaxation, not point evaluations.
import numpy as np,time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,vstack,hstack,eye
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
n=len(R);t=U/(U-L)
M=vstack([hstack([csr_matrix(R[:,:12]),-eye(n)]),
          hstack([csr_matrix(-t[:,None]*R[:,:12]),eye(n)])],format="csr")
rhs=np.r_[-R[:,-1],t*(R[:,-1]-L)]
bounds=list(zip(w["lo"],w["hi"]))+list(zip(np.zeros(n),U))
lower=[];upper=[]
start=time.time()
for j in range(768):
    obj=np.r_[D[j,:12],A[j]]
    a=linprog(obj,A_ub=M,b_ub=rhs,bounds=bounds,method="highs")
    b=linprog(-obj,A_ub=M,b_ub=rhs,bounds=bounds,method="highs")
    assert a.success and b.success
    lower.append(a.fun+D[j,-1]);upper.append(-b.fun+D[j,-1])
lower=np.array(lower);upper=np.array(upper)
print("time",time.time()-start)
print("LP inactive",np.flatnonzero(upper<=0).tolist())
print("LP active",np.flatnonzero(lower>=0).tolist())
print("lowest upper",[(int(i),float(upper[i])) for i in np.argsort(upper)[:30]])
print("highest lower",[(int(i),float(lower[i])) for i in np.argsort(lower)[-30:]])
print("scale values",np.unique(c["scale"]))
np.savez("/work/all_lp_bounds.npz",lower=lower,upper=upper)
