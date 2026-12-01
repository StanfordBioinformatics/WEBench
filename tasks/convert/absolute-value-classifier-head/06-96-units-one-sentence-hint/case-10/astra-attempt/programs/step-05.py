# WHY: Construct a candidate from algebraic identities and weight-tensor decompositions, without behavior-based fitting.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A,c,lo,hi=[z[k] for k in ["S","b","A","c","lo","hi"]]
labels=np.load("/work/group_info.npz")["labels"]
B=np.c_[S,b]
positive=np.array([3,14,22,42,71,74,82,93,98,105,112,120])
cancel_groups=[0,8,27,63]
affine=.5*(A@B)
affine+=.5*(A[:,positive]@B[positive])
rows=[]; cols=[]; metadata=[]
for k in range(labels.max()+1):
    g=np.where(labels==k)[0]
    if k in cancel_groups or np.any(np.isin(g,positive)):
        continue
    if len(g)==1:
        r=B[g[0]].copy()
        cc=A[:,g[0]]/2
    else:
        signs=np.sign(B[g]@B[g[0]])
        M=.5*A[:,g]@(B[g]*signs[:,None])
        u,s,vt=np.linalg.svd(M,full_matrices=False)
        r=vt[0]
        cc=u[:,0]*s[0]
    rows.append(r); cols.append(cc); metadata.append(g.tolist())
R=np.array(rows); D=np.array(cols).T
print("nonlinear units",len(rows))
print("affine singular values",np.linalg.svd(affine[:,:128],compute_uv=False))
print("affine Frobenius norm",np.linalg.norm(affine[:,:128]),"bias",affine[:,-1])
L=affine[:,:128]; k=affine[:,-1]
shift=1-np.minimum(L,0)@hi-np.maximum(L,0)@lo
V=np.r_[R[:,:128],L]
d=np.r_[R[:,128],shift]
C=np.c_[D,np.eye(12)]
e=k-shift
assert V.shape==(96,128) and C.shape==(12,96)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design.npz",R=R,D=D,affine=affine,positive=positive,cancel_groups=np.array(cancel_groups))
print("max parameter magnitude",max(np.max(abs(x)) for x in [V,d,C,e]))
rng=np.random.default_rng(9901)
ix=rng.permutation(512)
np.save("/work/probe_order.npy",ix)
for t in range(50):
    np.save("/work/probe_%02d.npy"%t,np.asarray(W["calibration"])[ix[t*8:(t+1)*8]])
print("Saved candidate and fixed random probe batches.")
