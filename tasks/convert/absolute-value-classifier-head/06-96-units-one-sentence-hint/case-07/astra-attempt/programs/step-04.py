# WHY: Construct a 96-unit candidate solely from weight decompositions, summary-based structural analysis, and exact box bounds.
import numpy as np
z=np.load("/work/source_copy.npz")
s=np.load("/work/summaries.npz")
S,b,A,c=[z[k] for k in ["src_W","src_b","src_A","src_c"]]
lo,hi=z["box_lo"],z["box_hi"]
R=np.c_[S,b]
mu,cov=s["mu"],s["cov"]
pairs=[tuple(map(int,p)) for p in s["pairs"]]
cancel=[]
merge=[]
for i,j in pairs:
    incos=R[i]@R[j]/(np.linalg.norm(R[i])*np.linalg.norm(R[j]))
    outcos=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    (cancel if incos>0 and outcos<-.999 else merge).append((i,j))
linear=np.array([13,16,27,35,42,44,66,69,102,106,110])
paired={i for p in pairs for i in p}
single=[i for i in range(128) if i not in paired and i not in linear]
rows=[]; cols=[]; labels=[]
for i in single:
    rows.append(R[i])
    cols.append(A[:,i]/2)
    labels.append(f"single_{i}")
merge_residuals=[]
for i,j in merge:
    sign=1.0 if R[i]@R[j]>=0 else -1.0
    P=np.outer(A[:,i]/2,R[i])+np.outer(A[:,j]/2,sign*R[j])
    U,t,Q=np.linalg.svd(P,full_matrices=False)
    orientation=1.0 if Q[0]@R[i]>=0 else -1.0
    rows.append(orientation*Q[0])
    cols.append(orientation*t[0]*U[:,0])
    labels.append(f"merge_{i}_{j}")
    merge_residuals.append((i,j,np.linalg.norm(t[1:])))
L=(A@S+A[:,linear]@S[linear])/2
k=c+(A@b+A[:,linear]@b[linear])/2
shift=1-(np.maximum(L,0)@lo+np.minimum(L,0)@hi)
for j in range(12):
    rows.append(np.r_[L[j],shift[j]])
    cols.append(np.eye(12)[:,j])
    labels.append(f"affine_{j}")
Rout=np.array(rows,dtype=np.float64)
C=np.array(cols,dtype=np.float64).T
V=Rout[:,:128].copy(); d=Rout[:,128].copy(); e=(k-shift).copy()
assert V.shape==(96,128) and C.shape==(12,96)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",linear=linear,merge=np.array(merge),cancel=np.array(cancel),
         single=np.array(single),labels=np.array(labels),L=L,k=k)
np.save("/work/eval_000.npy",z["calibration"][:8])
print("single / merged / affine",len(single),len(merge),12)
print("cancelled pairs",cancel)
print("merged tensor residual norms",merge_residuals)
print("max magnitudes",{name:np.max(np.abs(value)) for name,value in dict(V=V,d=d,C=C,e=e).items()})
print("affine box lower bounds",shift+np.maximum(L,0)@lo+np.minimum(L,0)@hi)
# Lipschitz upper bounds for the omitted absolute terms, using only second moments.
def moment_norm(r):
    return np.sqrt(max(0,r[:-1]@cov@r[:-1]+(r[:-1]@mu+r[-1])**2))
bounds=[]
for i,j in cancel:
    alpha=(R[j]@R[i])/(R[i]@R[i])
    residual=R[j]-alpha*R[i]
    bound=(np.linalg.norm(A[:,i]+alpha*A[:,j])*moment_norm(R[i])
           +np.linalg.norm(A[:,j])*moment_norm(residual))/2
    bounds.append(bound/np.sqrt(12))
print("omitted-term RMS upper bounds from summaries",bounds,"sum",sum(bounds))
