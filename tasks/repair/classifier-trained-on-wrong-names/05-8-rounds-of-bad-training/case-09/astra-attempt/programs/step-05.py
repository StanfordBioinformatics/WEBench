# WHY: Inspect singular-vector alignments between head weights and weight-derived directions; no network evaluation.
import numpy as np
from scipy.linalg import svd
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.column_stack([W["fc1_w"],W["fc1_b"]]); B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D=np.load("/work/head_geometry.npz"); q=D["q"]; C=D["C"]; G=D["G"]
u,s,v=svd(A,full_matrices=False)
r=np.ones(129);r[-1]=0;r/=np.linalg.norm(r)
cb=np.r_[W["conv6_b"],0.];cb/=np.linalg.norm(cb)
cn=np.r_[np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),0.];cn/=np.linalg.norm(cn)
print("mode, singular value, right uniform alignment, right conv6bias alignment, right conv6norm alignment, right positive fraction, q left alignment:")
print(np.column_stack([np.arange(1,21),s[:20],v[:20]@r,v[:20]@cb,v[:20]@cn,(v[:20]>0).mean(1),u[:,:20].T@q[:128]/np.linalg.norm(q[:128])]))
print("q vs fc1 row means corr",np.corrcoef(q[:128],A[:,:128].mean(1))[0,1])
print("B corrected row weight sums",D["Bc"][:,:128].sum(1))
print("B corrected times A uniform direction",(D["Bc"][:,:128]@A)@r)
print("B corrected times A bias",D["Bc"][:,:128]@A[:,-1]+D["Bc"][:,-1])
print("B group-weight norms by A singular-space cutoff:")
print([(k,np.linalg.norm(G@B[:,:128]@u[:,:k],axis=1)) for k in [2,3,8,12,20,40,128]])
print("B contrast-weight norms by A singular-space cutoff:")
print([(k,np.linalg.norm(C@B[:,:128]@u[:,:k],axis=1)) for k in [2,3,8,12,20,40,128]])
print("q projected norms",[(k,np.linalg.norm(q[:128]@u[:,:k])) for k in [2,3,8,12,20,40,128]])
print("A-mode 3 left values/column mean and mode 3 right quantiles")
print(np.quantile(u[:,2],[0,.1,.25,.5,.75,.9,1]), np.quantile(v[2,:128],[0,.1,.25,.5,.75,.9,1]))
