# WHY: Construct the target by algebraic conversion, weight-tensor compression,
# and affine-folding choices scored solely by ellipsoidal weight bounds.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
H=np.load("/work/structure.npz")
S,b,A,c,lo,hi=[D[k] for k in ["S","b","A","c","lo","hi"]]
mu,cov,labels=[M[k] for k in ["mu","cov","labels"]]
Q=H["Q"]; merge=H["merge"]; cancel=H["cancel"]; foldable=H["foldable"]
T=np.column_stack([S,b]); r=np.linalg.norm(T,axis=1)
m=S@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))
fold_bounds=np.linalg.norm(A[:,foldable],axis=0)*np.maximum(4*sd[foldable]-np.abs(m[foldable]),0)/np.sqrt(12)
fold=foldable[np.argsort(fold_bounds,kind="stable")[:12]]
discard=set(cancel.ravel().tolist()); folded=set(fold.tolist())
merged=set(merge.ravel().tolist())
rows=[]; cols=[]; descriptions=[]
weight_residuals=[]
for g in merge:
    U=T[g]/r[g,None]
    U=U*np.sign(U@U[0])[:,None]
    B=A[:,g]*r[g]
    K=B@U
    eig,P=np.linalg.eigh(K@Q@K.T)
    p=P[:,-1]
    t=p@K
    if t@U[0]<0:
        p=-p; t=-t
    rows.append(t); cols.append(.5*p); descriptions.append("merge:"+",".join(map(str,g)))
    E=K-np.outer(p,t)
    weight_residuals.append(np.sqrt(max(0,np.trace(E@Q@E.T)))/2/np.sqrt(12))
for i in range(128):
    if i not in discard and i not in folded and i not in merged:
        rows.append(T[i]); cols.append(.5*A[:,i]); descriptions.append("source:"+str(i))
assert len(rows)==84, len(rows)
affine=.5*A@T
affine+=.5*(A[:,fold]*np.sign(m[fold]))@T[fold]
affine[:,128]+=c
lin=affine[:,:128]
box_min=np.maximum(lin,0)@lo+np.minimum(lin,0)@hi
offset=np.maximum(0,-box_min)+1
V=np.vstack([np.array(rows)[:,:128],lin]).astype(np.float64)
d=np.r_[np.array(rows)[:,128],offset].astype(np.float64)
C=np.column_stack([np.array(cols).T,np.eye(12)]).astype(np.float64)
e=(affine[:,128]-offset).astype(np.float64)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design_record.npz",fold=fold,merge=merge,cancel=cancel,
         descriptions=np.array(descriptions),weight_residuals=weight_residuals)
print("folded source units",fold.tolist())
print("nonlinear units",len(rows),"total",len(d))
print("linear-unit certified minimum",np.min(box_min+offset))
print("rank-one tensor residual RMS bounds: sum",np.sum(weight_residuals),"max",np.max(weight_residuals))
print("maximum parameter magnitude",max(np.max(np.abs(v)) for v in [V,d,C,e]))
