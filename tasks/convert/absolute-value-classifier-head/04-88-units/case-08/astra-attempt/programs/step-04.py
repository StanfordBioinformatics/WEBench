# WHY: Build fixed analytic candidates by merging aligned weights, dropping cancellations,
# and trading weak absolute terms for a higher-rank affine representation.
import numpy as np, json
Z=np.load("/work/source_arrays.npz");S=Z["S"];b=Z["b"];A=Z["A"];c=Z["c"];lo=Z["lo"];hi=Z["hi"]
st=np.load("/work/statistics.npz");mu=st["mu"];cov=st["cov"]
g=np.load("/work/geometry.npz");T=g["T"];norm=g["norm"];U=g["U"];labels=g["labels"]
dec=np.load("/work/decomposition.npz")
aff=dec["aff"]; dead=np.array([108,124]); cancel=dec["cancel"]
excluded=set(aff)|set(dead)|set(cancel.ravel())
rows=[];cols=[];groups=[];merge_bounds=[]
H=np.block([[cov+np.outer(mu,mu),mu[:,None]],[mu[None,:],np.ones((1,1))]])
for lab in np.unique(labels):
    ids=np.flatnonzero(labels==lab)
    if any(int(i) in excluded for i in ids): continue
    if len(ids)==1:
        i=ids[0];r=T[i].copy();co=A[:,i]/2
        mb=0.
    else:
        signs=np.sign(U[ids]@U[ids[0]])
        aligned=U[ids]*signs[:,None]
        out=A[:,ids]*norm[ids][None,:]/2
        co=out.sum(axis=1)
        M=out@aligned
        r=co@M/(co@co)
        # Lipschitz triangle bound, purely from row differences and second moments.
        mb=sum(np.linalg.norm(out[:,j])*np.sqrt(max(0,(aligned[j]-r)@H@(aligned[j]-r)))
               for j in range(len(ids)))/np.sqrt(12)
    rows.append(r);cols.append(co);groups.append(ids.tolist());merge_bounds.append(mb)
R=np.array(rows);O=np.array(cols).T
means=R[:,:128]@mu+R[:,128]
second=np.einsum("ij,jk,ik->i",R,H,R)
mid=(np.abs(means)+np.sqrt(np.maximum(second,0)))/2
salience=np.linalg.norm(O,axis=0)*np.sqrt(np.maximum(second,0))/np.sqrt(12)
order=np.argsort(salience)
print("nonlinear groups after negative folds",len(groups))
print("weakest groups and uncentered abs RMS upper bounds")
for i in order[:10]: print(groups[i],salience[i], "moment-bound midpoint",mid[i])
B=.5*A@S+.5*A[:,aff]@S[aff]-.5*A[:,dead]@S[dead]
k=c+.5*A@b+.5*A[:,aff]@b[aff]-.5*A[:,dead]@b[dead]
# Fold each nearly cancelling absolute pair into its moment-bound constant.
ci=cancel.ravel()
cm=S[ci]@mu+b[ci]
cs=np.einsum("ij,jk,ik->i",S[ci],cov,S[ci])+cm*cm
k=k+.25*A[:,ci]@(np.abs(cm)+np.sqrt(np.maximum(cs,0)))
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
left,sv,_=np.linalg.svd(B@root,full_matrices=False)
metadata={}
for rank in (10,11,12):
    drop=order[:len(groups)-(88-rank)]
    keep=np.setdiff1d(np.arange(len(groups)),drop)
    L=left[:,:rank]
    F=L.T@B
    Br=L@F
    intercept=k+O[:,drop]@mid[drop]+(B-Br)@mu
    lower=np.maximum(F,0)@lo+np.minimum(F,0)@hi
    shift=1.0-lower
    V=np.vstack([R[keep,:128],F])
    d=np.concatenate([R[keep,128],shift])
    C=np.column_stack([O[:,keep],L])
    e=intercept-L@shift
    path=f"/work/candidate_r{rank}.npz"
    np.savez(path,V=np.asarray(V,dtype=np.float64),d=np.asarray(d,dtype=np.float64),
             C=np.asarray(C,dtype=np.float64),e=np.asarray(e,dtype=np.float64))
    metadata[str(rank)]={"file":path,"folded_groups":[groups[i] for i in drop],
                         "affine_RMS":float(np.linalg.norm(sv[rank:])/np.sqrt(12))}
    print("candidate",rank,metadata[str(rank)],"shape",V.shape,
          "max_weight",max(np.max(np.abs(t)) for t in [V,d,C,e]))
print("sum merge Lipschitz bounds",sum(merge_bounds))
print("affine spectrum after negative folds",sv)
with open("/work/design.json","w") as f:json.dump(metadata,f,indent=2)
# Fix a shuffled evaluation order before any EXECUTE results.
X=np.load("/work/calibration.npy")
perm=np.random.default_rng(1701).permutation(len(X))
np.save("/work/evaluation_order.npy",perm)
for t in range(10):
    np.save(f"/work/compare_{t:02d}.npy",X[perm[4*t:4*t+4]])
for t in range(40):
    np.save(f"/work/validate_{t:02d}.npy",X[perm[40+8*t:48+8*t]])
import shutil
shutil.copyfile("/work/candidate_r10.npz","/work/answer.npz")
