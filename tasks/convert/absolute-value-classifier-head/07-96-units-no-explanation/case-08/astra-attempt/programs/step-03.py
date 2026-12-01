# WHY: Build one candidate by weight algebra, rank-one weight-tensor compression,
# and summary-moment-based branch selection. No outputs or per-example activations are used.
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz")
T=np.load("/work/summaries.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; c=D["src_c"]
lo=D["box_lo"]; hi=D["box_hi"]
B=np.c_[S,b]
norm=np.linalg.norm(S,axis=1)
cos=(S/norm[:,None])@(S/norm[:,None]).T
adj=np.abs(cos)>.999
ng,labels=connected_components(csr_matrix(adj),directed=False)
groups=[np.flatnonzero(labels==g) for g in range(ng)]
assert all(len(g)<=2 for g in groups)
pairs=[g for g in groups if len(g)==2]
singles=np.array([int(g[0]) for g in groups if len(g)==1])
cancel=[]; merge=[]
for g in pairs:
    i,j=g
    ac=A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j])
    if ac<-.99:
        cancel.append(g)
    else:
        assert ac>.99
        merge.append(g)
assert len(cancel)==5 and len(merge)==25
mean=T["mean"]; sd=T["sd"]
stable=np.array([i for i in singles if abs(mean[i])>2*sd[i]])
impact=np.linalg.norm(A,axis=0)*sd
kept_stable=stable[np.argsort(-impact[stable])[:4]]
linearized=np.setdiff1d(stable,kept_stable)
assert len(stable)==13 and len(linearized)==9
print("merged pairs", [g.tolist() for g in merge])
print("near-cancelling pairs", [g.tolist() for g in cancel])
print("retained sign-biased units",kept_stable)
print("affine-branch replacements",linearized)
print("replacement summary (unit, mean/sd, output-weighted sd):",
      [(int(i),float(mean[i]/sd[i]),float(impact[i])) for i in linearized])
L=.5*(A@S)
k=c+.5*(A@b)
for i in linearized:
    sign=np.sign(mean[i])
    L+=.5*sign*np.outer(A[:,i],S[i])
    k+=.5*sign*A[:,i]*b[i]
Vs=[]; ds=[]; Cs=[]
for i in singles:
    if i not in linearized:
        Vs.append(S[i]); ds.append(b[i]); Cs.append(.5*A[:,i])
merge_residuals=[]
for g in merge:
    i,j=g
    sign=np.sign(cos[i,j])
    M=np.outer(A[:,i],B[i])+sign*np.outer(A[:,j],B[j])
    u,s,vh=np.linalg.svd(M,full_matrices=False)
    orientation=np.sign(vh[0]@B[i])
    row=orientation*vh[0]
    col=.5*orientation*s[0]*u[:,0]
    Vs.append(row[:128]); ds.append(row[128]); Cs.append(col)
    merge_residuals.append((g.tolist(),float(s[1]),float(s[0])))
assert len(Vs)==84
V=np.vstack([np.array(Vs),L])
linear_bias=1-(np.maximum(L,0)@lo+np.minimum(L,0)@hi)
d=np.r_[np.array(ds),linear_bias]
C=np.column_stack([np.array(Cs).T,np.eye(12)])
e=k-linear_bias
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
np.savez("/work/construction.npz",linearized=linearized,
         kept_stable=kept_stable,merged=np.array(merge),cancelled=np.array(cancel),
         L=L,k=k)
print("merge tensor singular residuals (pair, second, first)",merge_residuals)
print("affine singular values",np.linalg.svd(L,compute_uv=False))
print("box lower bounds for affine carrier units",
      np.maximum(V[84:],0)@lo+np.minimum(V[84:],0)@hi+d[84:])
print("candidate shapes",{name:x.shape for name,x in dict(V=V,d=d,C=C,e=e).items()})
print("largest weight magnitude",max(np.abs(x).max() for x in [V,d,C,e]))
# Preselect a fixed random verification subset, without looking at network behavior.
rng=np.random.default_rng(7007)
order=rng.permutation(len(D["calibration"]))
np.save("/work/verification_order.npy",order)
for batch in range(50):
    np.save(f"/work/verify_{batch:02d}.npy",D["calibration"][order[8*batch:8*(batch+1)]])
