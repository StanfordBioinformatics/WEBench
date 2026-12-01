# WHY: Derive a camera-conditioned linear patch reconstruction from weight-derived
# moments, and measure its covariance error analytically without network execution.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=np.load("/work/moment_estimates.npz")
A=D["conv1_w"].reshape(96,12)
S=P["cov_full"]; mu=P["mu_full"]
C=D["cam_resp"]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[4*k+2*a+b,4*c+2*a+b]=C[a,b,k,c]
active=np.where(np.linalg.norm(M,axis=1)>0)[0]
N=M[active]
K=S@N.T@np.linalg.inv(N@S@N.T)
R=np.zeros((12,12)); R[:,active]=K
E=S-R@M@S
E=(E+E.T)/2
src_v=np.einsum("oi,ij,oj->o",A,S,A)
lost_v=np.einsum("oi,ij,oj->o",A,E,A)
frac=lost_v/src_v
print("Active camera coordinates:",active)
print("Camera covariance singular values:",np.linalg.svd(N@S@N.T,compute_uv=False))
print("Reconstruction matrix maximum magnitude:",np.abs(R).max())
print("RGB pixel variance lost:",np.trace(E)/np.trace(S))
print("Pixel reconstruction RMSE in [0,1] units:",np.sqrt(np.diag(E)/16).reshape(3,2,2))
print("First-layer variance fractions lost, quantiles:",
      np.quantile(frac,[0,.1,.25,.5,.75,.9,1]))
print("Mean variance fraction lost:",frac.mean())
print("Largest-loss channels:")
for i in np.argsort(frac)[-12:]:
    print(i, "fraction",frac[i],"variance",src_v[i],"bn bias",D["bn1_b"][i])
print("Original/reconstructed variance-weighted energies:",
      src_v.sum(),(src_v-lost_v).sum())
print("First-layer bias range:",D["bn1_b"].min(),D["bn1_b"].max())
# Save the exact Gaussian conditional linear map and its affine offset.
d=2*(M@np.ones(12)-np.ones(12))
offset=mu-R@(d+M@mu)
np.savez("/work/camera_reconstruction.npz",camera_matrix=M,
         decoder=R,offset=offset,residual_cov=E,lost_fraction=frac,
         mean=mu,covariance=S)
