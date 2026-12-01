# WHY: Derive a flat-field-exact camera inverse from the camera and BN-derived spatial
# covariance. Compare only linear operators and weight-space errors, not network behavior.
import numpy as np
S=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_stats.npz")
D=np.load("/work/demosaic_design.npz")
T=P["T"]; cov=D["cov"]; M=D["M"]
E=np.kron(np.eye(3),np.ones((4,1)))
B=M@E
modes=T@cov@T.T
ix=np.arange(3)*4
modes[np.ix_(ix,ix)]=0
spatial=T.T@modes@T
V=M@spatial@M.T
Vi=np.linalg.inv(V)
G=np.linalg.solve(B.T@Vi@B,B.T@Vi)
K=E@G+spatial@M.T@Vi@(np.eye(4)-B@G)
Kconst=E@np.linalg.pinv(B)
C=S["conv1_w"].reshape(96,12)
alpha=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
print("Camera colour matrix singular values:",np.linalg.svd(B,compute_uv=False))
print("Spatial measurement covariance eigenvalues:",np.linalg.eigvalsh(V))
print("DC identity error:",np.max(abs(K@B-E)))
print("Measurement identity error:",np.max(abs(M@K-np.eye(4))))
print("Max inverse coefficient:",np.max(abs(K)))
for name,L in [("constant-cell pseudoinverse",Kconst),("DC-preserving spatial inverse",K)]:
    err=C@(L@M-np.eye(12))
    vv=np.einsum("oi,ij,oj->o",err,cov,err)
    print(name, "raw weight-space relative squared error",
          np.sum(vv)/np.sum(np.diag(C@cov@C.T)))
    print(name, "BN-normalized weight-space mean squared error",
          np.mean(alpha**2*vv))
    print(name, "per-channel relative error quantiles",
          np.quantile(vv/S["bn1_var"],[0,.1,.25,.5,.75,.9,1]))
print("DC-preserving inverse:\n",K)
np.savez("/work/dc_preserving_design.npz",K=K,M=M,E=E,spatial=spatial)
