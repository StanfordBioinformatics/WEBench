# WHY: Compute weight-only head summaries and matrix alignments; no network inputs or activations are evaluated.
import numpy as np
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
s=np.stack([A.mean(1),A.std(1),np.linalg.norm(A,axis=1),a,V.mean(0),V.std(0),V.max(0)],axis=1)
print("fc1 row summaries: index mean std norm bias; fc2 column mean std max")
for j in np.argsort(A.mean(1)):
    print(j,s[j])
print("correlations class weights with [fc1 mean,std,norm,bias; fc2 mean,std,max]")
print(np.corrcoef(V,s.T)[:12,12:])
for cutoff in [-.02,-.01,0,.01,.02]:
    sel=A.mean(1)>cutoff
    print("A.mean >",cutoff,"count",sel.sum(),"V class means",V[:,sel].mean(1))
print("singular values fc1",np.linalg.svd(A,compute_uv=False))
print("V @ A row means", (V@A).mean(1))
print("V @ a",V@a)
print("fc2 row Gram (cosines)")
print((V@V.T)/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
