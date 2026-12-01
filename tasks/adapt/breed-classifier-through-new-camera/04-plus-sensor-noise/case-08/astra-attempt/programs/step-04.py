# WHY: Estimate an analytic regularization scale from folded-weight Gram matrices, without running any network.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"].reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1)
lum=np.ones((3,3))/3
chrom=np.eye(3)-lum
scales=np.array([0.35,1.,3.,10.,40.,1e6])
spatial=np.exp(-dist[None,:,:]/scales[:,None,None])
terms=[]
for color in [lum,chrom]:
    for cov in spatial:
        terms.append(np.einsum("oci,cd,ij,odj->o",K,color,cov,K))
G=np.array(terms).T
coef,res=nnls(G,np.ones(32))
print("Spatial scales:",scales)
print("Unregularized coefficients, luminance then opponent:",coef.reshape(2,-1))
print("Gram-equation RMS:",res/np.sqrt(32))
print("Estimated pixel color covariance:\n",coef[:6].sum()*lum+coef[6:].sum()*chrom)
print("Filter squared norms:",np.sum(K*K,axis=(1,2)))
print("Kernel quadratic forms:",G@coef)
# Also report a conservative broad prior, not a data-driven estimate.
prior=np.array([[.04,.12,.32,.75,1.2,.45],[.008,.012,.025,.045,.07,.04]])
print("Broad-prior quadratic forms:",G@prior.ravel())
np.savez("/work/kernel_prior_analysis.npz",scales=scales,coefficients=coef.reshape(2,-1),
         gram=G,prior=prior)
