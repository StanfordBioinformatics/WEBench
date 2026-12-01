# WHY: Compute weight-only geometry of conv6 kernels and BASE biases, plus residuals of specialist changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
t=(8-np.abs(np.arange(7)-3))/8
K={s:np.einsum("oik,k->oi",W[s+"_conv6_w"][:,:,:,0],t) for s in ["base","A","B"]}
# Ridge decomposition of a bias weight vector in a kernel-weight coordinate system.
# This is an operation between supplied weight tensors, not a forward pass.
U,sv,Vh=np.linalg.svd(K["base"],full_matrices=False)
print("base spatial-sum kernel singular values",sv)
direction=-Vh.T@((sv/(sv**2+0.1))* (U.T@W["base_conv6_b"]))
np.save("/work/bias_direction.npy",direction)
print("weight-derived bias direction",direction)
for s in ["A","B"]:
    d6=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,z,v=np.linalg.svd(d6,full_matrices=False)
    coeff=u[:,0]*z[0]*(1 if v[0].sum()>0 else -1)
    residual=np.linalg.norm(d6-u[:,:1]*z[:1]@v[:1],axis=1)
    score=K[s]@direction+W[s+"_conv6_b"]
    print("\n",s,"bias-direction scores sorted",np.sort(score))
    print("id, score, delta coefficient, residual norm")
    print(np.stack([np.arange(128),score,coeff,residual],axis=1)[np.argsort(score)])
