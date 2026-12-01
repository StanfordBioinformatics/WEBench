# WHY: Recover a weight-derived centering direction from BASE's affine parameters, not from network activations.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=4,suppress=True,linewidth=170)
k=W["base_conv6_w"][:,:,:,0]
valid=np.array([5,6,7,8,7,6,5],dtype=float)/8
s=np.einsum("oiy,y->oi",k,valid)
sv=np.linalg.svd(s,compute_uv=False)
print("summed-kernel sv",sv[:12],sv[-8:])
# Fixed Tikhonov penalty: 1% of average column squared norm.
lam=.01*np.mean(np.sum(s*s,axis=0))
mu,err=nnls(np.vstack([s,np.sqrt(lam)*np.eye(128)]),
            np.r_[-W["base_conv6_b"],np.zeros(128)],maxiter=10000)
print("lambda",lam,"residual",np.linalg.norm(s@mu+W["base_conv6_b"]),
      "mu q",np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
print("mu",mu)
for p in ["base","A","B"]:
    c=np.einsum("oiy,y,i->o",W[p+"_conv6_w"][:,:,:,0],valid,mu)+W[p+"_conv6_b"]
    print(p,"centered bias",c)
np.save("/work/weight_center5.npy",mu)
