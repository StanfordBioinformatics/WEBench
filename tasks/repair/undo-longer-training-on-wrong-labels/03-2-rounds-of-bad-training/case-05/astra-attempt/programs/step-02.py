# WHY: Measure head-only correlations, spectra, and unit structure; no inputs or activations are evaluated.
import numpy as np
W=np.load("/work/weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("B quantiles by class\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B column sum quantiles",np.quantile(B.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("A row mean correlation with B",np.corrcoef(np.r_[A.mean(1)[None,:],B])[0,1:])
print("A row norm correlation with B",np.corrcoef(np.r_[np.linalg.norm(A,axis=1)[None,:],B])[0,1:])
print("bias1 correlation with B",np.corrcoef(np.r_[b[None,:],B])[0,1:])
C=B-B.mean(0)
print("B singular",np.linalg.svd(C,compute_uv=False))
print("B A row correlations\n",np.corrcoef(B@A))
print("B centered A norms",np.linalg.norm(C@A,axis=1))
print("B centered A row means",(C@A).mean(1))
print("B column std vs A row norm corr",np.corrcoef(B.std(0),np.linalg.norm(A,axis=1))[0,1])
for k in np.argsort(A.mean(1))[:8]:
    print("minmean unit",k,"Amean",A[k].mean(),"norm",np.linalg.norm(A[k]),"b",b[k],"B",B[:,k])
for k in np.argsort(A.mean(1))[-8:]:
    print("maxmean unit",k,"Amean",A[k].mean(),"norm",np.linalg.norm(A[k]),"b",b[k],"B",B[:,k])
U,S,V=np.linalg.svd(A,full_matrices=False)
print("A top left sv correlations to B\n",np.corrcoef(np.r_[U[:,:12].T,B])[:12,12:])
print("conv6 filter norms",np.quantile(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),[0,.1,.5,.9,1]))
print("conv6 biases",np.quantile(W["conv6_b"],[0,.1,.5,.9,1]))
print("attention",np.quantile(W["attn_q"],[0,.1,.5,.9,1]))
