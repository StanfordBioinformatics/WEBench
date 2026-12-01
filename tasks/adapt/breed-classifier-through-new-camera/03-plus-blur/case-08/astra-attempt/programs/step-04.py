# WHY: Compare analytic covariance models using folded-kernel norms alone.
# This neither computes activations on inputs nor uses network behavior.
import numpy as np
from scipy.optimize import nnls
w=np.asarray(W["conv1_w"]).reshape(32,3,15)
for alpha in (1.5,2.0,2.5,3.0):
    d=np.load("/work/operator_alpha_%s.npz"%str(alpha))
    G=d["G"]
    # Four PSD covariance components: shared luminance plus independent R,G,B.
    H=np.einsum("oci,ij,odj->ocd",w,G,w)
    F=np.column_stack((H.sum((1,2)),np.diagonal(H,axis1=1,axis2=2)))
    covcoef,res=nnls(F,np.ones(32))
    C=covcoef[0]*np.ones((3,3))+np.diag(covcoef[1:])
    print("alpha",alpha,"covariance coefficients",np.round(covcoef,5),
          "unit-normalization residual RMS",res/np.sqrt(32),
          "RGB variance",np.round(np.diag(C),4))
    print("kernel norms fixed prior",np.round(np.sqrt(np.einsum("ocd,cd->o",H,d["crgb"])),3))
    T=d["T"]
    print("operator transfer singular values",np.round(np.linalg.svd(T,compute_uv=False),3))
    print("DC transfer deviations",np.round(np.ones(15)@T-np.ones(15),4))
