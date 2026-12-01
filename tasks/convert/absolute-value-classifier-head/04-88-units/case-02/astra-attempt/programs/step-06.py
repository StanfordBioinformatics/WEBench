# WHY: Construct a revised analytic approximation from source weights and mean/covariance only.
# Retain less sign-stable units, then compress the affine weight matrix by a rank-10 projection.
import numpy as np
z=np.load("/work/source_arrays.npz"); st=np.load("/work/data_stats.npz")
ss=np.load("/work/structure.npz")
old=np.load("/work/answer.npz")
np.savez("/work/candidate_initial.npz",**{k:old[k] for k in old.files})
B=z["src_W"]; b=z["src_b"]; A=z["src_A"]; c=z["src_c"]
mu=st["mean"]; cov=st["cov"]; lo=z["box_lo"]; hi=z["box_hi"]
T=np.column_stack([B,b]); norms=np.linalg.norm(T,axis=1); U=T/norms[:,None]
m=B@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",B,cov,B))
active=np.where((b/norms>.7)&(m/sd>2.5))[0]
inactive=np.where((m/sd < -2.)&(b/norms<.2))[0]
labels=ss["labels"]
groups=[np.where(labels==i)[0] for i in range(labels.max()+1)]
ev,Q=np.linalg.eigh(cov); R=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
S=np.zeros((129,129)); S[:128,:128]=R; S[:128,128]=mu; S[128,128]=1.
Si=np.linalg.pinv(S,rcond=1e-13)
vs=[]; ds=[]; cs=[]; kept=[]; cancel=[]
for g in groups:
    O=A[:,g]*norms[g]
    cancel_ratio=np.linalg.norm(O.sum(axis=1))/np.linalg.norm(O,axis=0).sum()
    if len(g)>1 and U[g[0]]@U[g[-1]]>0 and cancel_ratio<.01:
        cancel.extend(g)
        continue
    if any(i in active or i in inactive for i in g):
        assert len(g)==1
        continue
    if len(g)==1:
        v=T[g[0]].copy(); coeff=.5*A[:,g[0]]
    else:
        signs=np.sign(U[g]@U[g[0]])
        M=.5*(A[:,g]*signs)@T[g]
        left,sing,right=np.linalg.svd(M@S,full_matrices=False)
        coeff=left[:,0]*sing[0]; v=right[0]@Si
        if v@T[g[0]]<0:
            v=-v; coeff=-coeff
    vs.append(v[:128]); ds.append(v[128]); cs.append(coeff); kept.append(g.tolist())
nnon=len(vs); rank=88-nnon
factors=np.full(128,.5); factors[active]=1.; factors[inactive]=0.
L=(A*factors)@B; k=c+(A*factors)@b
left,sing,right=np.linalg.svd(L@R,full_matrices=False)
P=left[:,:rank]
Lred=P@(P.T@L)
kred=k+(L-Lred)@mu
# Factor the retained affine matrix with exactly 'rank' sign-fixed units.
linV=P.T@L
linC=P
offsets=1.-(np.maximum(linV,0)@lo+np.minimum(linV,0)@hi)
V=np.vstack([np.array(vs),linV])
d=np.concatenate([np.array(ds),offsets])
C=np.column_stack([np.column_stack(cs),linC])
e=kred-linC@offsets
for arr in [V,d,C,e]:
    assert arr.dtype==np.float64 and np.isfinite(arr).all() and np.abs(arr).max()<=1e12
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/candidate_rank10.npz",V=V,d=d,C=C,e=e)
np.savez("/work/design_rank10.npz",active=active,inactive=inactive,cancel=np.array(cancel),
         L=L,Lred=Lred,k=k,kred=kred,rank=rank,nnon=nnon)
print("Active:",active.tolist(),"Inactive:",inactive.tolist())
print("Nonlinear count:",nnon,"Affine rank:",rank)
print("Affine weighted singular values:",sing)
print("Affine truncation relative RMS from covariance:",
      np.linalg.norm((L-Lred)@R)/np.sqrt(12)/2.46139150146327)
print("Box lower bounds for affine carriers:",
      np.maximum(linV,0)@lo+np.minimum(linV,0)@hi+offsets)
print("Max parameter:",max(np.abs(a).max() for a in [V,d,C,e]))
