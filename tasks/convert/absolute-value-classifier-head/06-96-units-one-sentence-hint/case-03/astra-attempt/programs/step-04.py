# WHY: Construct the target by stated algebraic weight transformations only.
# No network is evaluated and no behavioral data is used to choose weights.
import numpy as np
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
T=np.column_stack([S,b])
P=np.load("/work/structure.npz")
merge=P["merge"]; cancel=P["cancel"]; positive=P["positive"]
omission_bound=np.linalg.norm(A[:,positive],axis=0)*np.maximum(
    0,-(np.maximum(S[positive],0)@lo+np.minimum(S[positive],0)@hi+b[positive]))
retain=positive[np.argsort(omission_bound)[-3:]]
linearized=np.array(sorted(set(positive)-set(retain)),dtype=int)
paired=set(merge.ravel())|set(cancel.ravel())
single=np.array([i for i in range(128) if i not in paired and i not in linearized])
rows=[]; outs=[]; labels=[]
for i in single:
    rows.append(T[i].copy())
    outs.append(.5*A[:,i].copy())
    labels.append(f"single {i}")
merge_residuals=[]
for i,j in merge:
    sg=1. if T[i]@T[j]>=0 else -1.
    M=.5*(np.outer(A[:,i],T[i])+np.outer(A[:,j],sg*T[j]))
    uu,ss,vv=np.linalg.svd(M,full_matrices=False)
    orient=1. if vv[0]@T[i]>=0 else -1.
    row=orient*vv[0]
    out=orient*ss[0]*uu[:,0]
    rows.append(row); outs.append(out); labels.append(f"merge {i} {j}")
    merge_residuals.append(np.linalg.norm(M-np.outer(out,row)))
assert len(rows)==84, len(rows)
L=.5*A@S+.5*A[:,linearized]@S[linearized]
caff=c+.5*A@b+.5*A[:,linearized]@b[linearized]
lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
offset=1.-lower
for j in range(12):
    rows.append(np.r_[L[j],offset[j]])
    col=np.zeros(12); col[j]=1.
    outs.append(col); labels.append(f"affine output {j}")
rows=np.array(rows,dtype=np.float64)
V=rows[:,:128].copy()
d=rows[:,128].copy()
C=np.array(outs,dtype=np.float64).T.copy()
e=np.asarray(caff-offset,dtype=np.float64)
assert V.shape==(96,128) and d.shape==(96,) and C.shape==(12,96) and e.shape==(12,)
for a in (V,d,C,e):
    assert np.isfinite(a).all() and np.max(abs(a))<=1e12
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",single=single,merge=merge,cancel=cancel,
         linearized=linearized,retained_positive=retain,labels=np.array(labels))
np.save("/work/eval_000_008.npy",np.asarray(W["calibration"])[:8].copy())
print("saved answer; tensor shapes",V.shape,d.shape,C.shape,e.shape)
print("linearized",linearized, "retained positive",retain)
print("single abs units",len(single),"merged abs units",len(merge),"affine units",12)
print("largest rank-one tensor residual",max(merge_residuals))
print("certified affine-unit minimum preactivations",lower+offset)
print("max parameter magnitude",max(np.max(abs(a)) for a in (V,d,C,e)))
