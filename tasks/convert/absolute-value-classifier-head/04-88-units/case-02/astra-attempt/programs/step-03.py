# WHY: Build an analytic 88-unit conversion using weight consolidation, moment-based structural screening,
# and box-certified absolute-value encodings of an affine map. No individual inputs are evaluated.
import numpy as np
z=np.load("/work/source_arrays.npz"); st=np.load("/work/data_stats.npz")
ss=np.load("/work/structure.npz")
B=z["src_W"]; b=z["src_b"]; A=z["src_A"]; c=z["src_c"]
lo=z["box_lo"]; hi=z["box_hi"]
mu=st["mean"]; cov=st["cov"]
T=np.column_stack([B,b])
norm=np.linalg.norm(T,axis=1); U=T/norm[:,None]
labels=ss["labels"]; m=ss["means"]; sd=ss["stds"]
groups=[np.where(labels==i)[0] for i in range(labels.max()+1)]
active=np.where((b/norm>.7)&(m/sd>2.5))[0]
inactive=np.where((m/sd < -1.4)&(b/norm<.2))[0]
print("Affine-active approximation:",active.tolist())
print("Inactive approximation:",inactive.tolist())
cancel=[]
retained=[]
for g in groups:
    S=A[:,g]*norm[g]
    ratio=np.linalg.norm(S.sum(axis=1))/np.linalg.norm(S,axis=0).sum()
    if len(g)>1 and (U[g[0]]@U[g[-1]]>0) and ratio<.01:
        cancel.extend(g)
    elif all(i not in active and i not in inactive for i in g):
        retained.append(g)
    else:
        assert len(g)==1
print("Near-canceling units:",cancel)
print("Nonlinear groups retained:",len(retained))
# Moment metric of affine weight rows, represented without ever multiplying by sample inputs.
ev,Q=np.linalg.eigh(cov)
R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
S=np.zeros((129,129)); S[:128,:128]=R; S[:128,128]=mu; S[128,128]=1.
Sinv=np.linalg.pinv(S,rcond=1e-13)
Vs=[]; ds=[]; Cs=[]
merge_res=[]
for g in retained:
    signs=np.sign(U[g]@U[g[0]])
    Mg=.5*(A[:,g]*signs)@T[g]
    if len(g)==1:
        v=T[g[0]].copy()
        coeff=.5*A[:,g[0]]
    else:
        # Rank-one approximation to a 12x129 matrix made only from weight tensors.
        left,sing,right=np.linalg.svd(Mg@S,full_matrices=False)
        coeff=left[:,0]*sing[0]
        v=right[0]@Sinv
        if v@T[g[0]]<0: v=-v
        # abs ignores representative orientation, but output orientation must be retained.
        # Choose its orientation consistently with the oriented sum Mg.
        if (coeff[:,None]*v[None,:]*Mg).sum()<0:
            coeff=-coeff
        merge_res.append((g.tolist(),float(np.linalg.norm((Mg-np.outer(coeff,v))@S))))
    Vs.append(v[:128]); ds.append(v[128]); Cs.append(coeff)
# relu(t) = (|t|+t)/2. Keep the exact affine half for canceling groups as well.
factor=np.full(128,.5)
factor[active]=1.
factor[inactive]=0.
L=(A*factor)@B
k=c+(A*factor)@b
left,sing,right=np.linalg.svd(L,full_matrices=False)
for j in range(12):
    v=right[j]
    lower=np.maximum(v,0)@lo+np.minimum(v,0)@hi
    offset=1.-lower
    coeff=left[:,j]*sing[j]
    Vs.append(v); ds.append(offset); Cs.append(coeff)
    k=k-coeff*offset
V=np.array(Vs,dtype=np.float64); d=np.array(ds,dtype=np.float64)
C=np.column_stack(Cs).astype(np.float64); e=k.astype(np.float64)
assert V.shape==(88,128) and C.shape==(12,88)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",active=active,inactive=inactive,cancel=np.array(cancel),
         L=L,k=c+(A*factor)@b,nonlinear_count=len(retained))
print("Pair weight-matrix residuals:",merge_res)
print("Affine covariance-weighted singular values:",np.linalg.svd(L@R,compute_uv=False))
print("Affine encoding weight residual:",np.linalg.norm(C[:,-12:]@V[-12:]-L))
print("Affine encoding constant residual:",
      np.linalg.norm(e+C[:,-12:]@d[-12:]-(c+(A*factor)@b)))
print("Largest parameter:",max(np.max(np.abs(t)) for t in [V,d,C,e]))
# Prepare input files only; no network computations.
X=z["calibration"]
for start in range(0,512,8):
    np.save(f"/work/cal_{start:03d}.npy",X[start:start+8])
