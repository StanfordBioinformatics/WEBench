# WHY: Compute exact piecewise-linear maxima via sign enumeration and LP, and identify first-layer algebraic pair candidates.
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,hstack,eye,vstack
from itertools import product,combinations
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
sus=np.where(np.sum(A>0,axis=1)<10)[0]
maxima=np.full(768,np.inf)
for j in sus:
    pos=np.flatnonzero(A[j]>0); neg=np.flatnonzero(A[j]<0)
    base=hstack([csr_matrix(R[neg,:12]),-eye(len(neg))],format="csr")
    br=-R[neg,-1]
    opts=[]
    for bits in product([0,1],repeat=len(pos)):
        bits=np.array(bits); sel=pos[bits==1]
        sign=1-2*bits
        extra=hstack([csr_matrix(sign[:,None]*R[pos,:12]),csr_matrix((len(pos),len(neg)))],format="csr")
        mat=vstack([base,extra],format="csr")
        rhs=np.r_[br,-sign*R[pos,-1]]
        objx=D[j,:12]+A[j,sel]@R[sel,:12]
        const=D[j,-1]+A[j,sel]@R[sel,-1]
        res=linprog(-np.r_[objx,A[j,neg]],A_ub=mat,b_ub=rhs,
                    bounds=list(zip(w["lo"],w["hi"]))+[(0,None)]*len(neg),method="highs")
        if res.success: opts.append(-res.fun+const)
        else: assert res.status==2,res.message
    maxima[j]=max(opts)
    print("exact global maximum",int(j),maxima[j],"positive features",pos.tolist(),"feasible cases",len(opts))
omit=np.r_[sus,[249,366]]
keep=np.setdiff1d(np.arange(768),omit)
inds,scale=c["inds"],c["scale"]
candidates=[]
for g in range(len(R)):
    for i,k in combinations(np.where(inds==g)[0],2):
        if scale[i]*scale[k]<=0: continue
        v=w["W2"][:,i]*abs(scale[i])+w["W2"][:,k]*abs(scale[k])
        if np.all(v[keep]==0):
            candidates.append((i,k))
            print("L1 pair candidate",int(i),int(k),"affected rows",[(int(j),float(v[j])) for j in np.flatnonzero(v)])
print("candidate pair count",len(candidates))
np.savez("/work/exactmax.npz",maxima=maxima,sus=sus,pairs=np.array(candidates,dtype=int).reshape(-1,2))
