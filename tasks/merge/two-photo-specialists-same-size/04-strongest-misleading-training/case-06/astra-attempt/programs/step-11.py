# WHY: Derive a centering direction solely from BASE weight/bias relations and inspect specialist filter geometry.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.cluster.vq import kmeans2
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=W["base_conv6_w"][:,:,:,0].sum(axis=2)
b=W["base_conv6_b"]
# Nonnegative ridge solution of the affine centering relation in BASE.
ridge=0.05
mu=lsq_linear(np.r_[C,np.sqrt(ridge)*np.eye(128)],
              np.r_[-b,np.zeros(128)],bounds=(0,np.inf),tol=1e-12).x
print("weight-derived center quantiles",np.quantile(mu,[0,.1,.25,.5,.75,.9,1]))
print("BASE centering residual norm",np.linalg.norm(C@mu+b))
np.save("/work/weight_center.npy",mu)
for s in ("A","B"):
    c=W[s+"_conv6_w"].reshape(128,-1)
    d=c-W["base_conv6_w"].reshape(128,-1)
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    z=W[s+"_conv6_w"][:,:,:,0].sum(axis=2)@mu+W[s+"_conv6_b"]
    print(s,"weight-derived affine offsets",z)
    print(s,"offset < -0.5",np.flatnonzero(z<-.5))
    # Cluster weight updates in their leading eight-dimensional subspace.
    feat=d@vt[:8].T
    ctr,labels=kmeans2(feat,3,minit="++",seed=13,iter=100)
    for j in range(3):
        ids=np.flatnonzero(labels==j)
        print(s,"update cluster",j,"n",len(ids),"ids",ids,
              "mean inferred offset",z[ids].mean())
