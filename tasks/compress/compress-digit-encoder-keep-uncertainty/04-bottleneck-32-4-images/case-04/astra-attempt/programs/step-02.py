# WHY: Inspect weight geometry and calibration moments; no network execution.
import numpy as np
A=W["W"]; M=W["M"]; L=W["L"]; B=W["D1"]; C=W["D2"]
print("mean-head row norms:", np.linalg.norm(M,axis=1))
print("logvar-head row norms:", np.linalg.norm(L,axis=1))
print("decoder latent column norms:", np.linalg.norm(B,axis=0))
print("logvar-head row sums:", L.sum(axis=1))
print("decoder D1 singular values:", np.linalg.svd(B,compute_uv=False))
print("decoder D2 singular values:", np.linalg.svd(C,compute_uv=False))
print("input weight column norms:\n", np.linalg.norm(A,axis=0).reshape(8,8))
print("decoder output row norms:\n", np.linalg.norm(C,axis=1).reshape(8,8))
X=W["X_cal"]
print("calibration pixel second moments:\n", np.mean(X**2,axis=0).reshape(8,8))
print("decoder output bias:\n", W["e2"].reshape(8,8))
print("decoder hidden bias quantiles:", np.quantile(W["e1"],[0,.1,.5,.9,1]))
print("head-column squared-norm quantiles:",np.quantile(np.sum(M*M+8*L*L,axis=0),[0,.1,.5,.9,1]))
