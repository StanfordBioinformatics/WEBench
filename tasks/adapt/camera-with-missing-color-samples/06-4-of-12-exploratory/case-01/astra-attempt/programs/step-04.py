# WHY: Build a covariance-based camera inverse using weight arrays only, and quantify
# its retained first-layer variance algebraically without evaluating any network input.
import numpy as np
S=np.load("/work/source_arrays.npz")
P=np.load("/work/patch_stats.npz")
T=P["T"]
modes=T@P["cov_aniso"]@T.T
cov_modes=np.zeros((12,12))
for k in range(4):
    ix=np.arange(3)*4+k
    B=modes[np.ix_(ix,ix)]
    e,U=np.linalg.eigh(B)
    cov_modes[np.ix_(ix,ix)]=(U*np.maximum(e,0))@U.T
cov=T.T@cov_modes@T
M=np.zeros((4,12))
A=S["cam_resp"]
for a in range(2):
    for b in range(2):
        s=2*a+b
        for c in range(3):
            M[s,4*c+s]=A[a,b,0,c]
K=cov@M.T@np.linalg.inv(M@cov@M.T)
C=S["conv1_w"].reshape(96,12)
Cv=C@cov@C.T
Cr=C@K@M@cov@C.T
ratio=np.diag(Cr)/np.diag(Cv)
alpha=S["bn1_g"]/np.sqrt(S["bn1_var"]+1e-5)
print("Retained variance ratio quantiles:",np.quantile(ratio,[0,.1,.25,.5,.75,.9,1]))
print("Mean retained variance, raw:",np.trace(Cr)/np.trace(Cv))
print("Mean retained variance, BN-weighted:",np.sum(alpha**2*np.diag(Cr))/np.sum(alpha**2*np.diag(Cv)))
print("Lowest-retained channels (index, ratio, bn1 variance, bn1 bias):")
for i in np.argsort(ratio)[:12]:
    print(i,ratio[i],S["bn1_var"][i],S["bn1_b"][i])
# Compare the DC and non-DC blocks of the reconstruction as operators.
R=T@K@M@T.T
ix=np.arange(3)*4
print("DC reconstruction matrix:\n",R[np.ix_(ix,ix)])
print("Camera inverse max magnitude:",abs(K).max())
print("Inference from variance equations: covariance residual after PSD projection",
      np.linalg.norm(np.diag(Cv)-S["bn1_var"])/np.linalg.norm(S["bn1_var"]))
np.savez("/work/demosaic_design.npz",cov=cov,M=M,K=K,mu=P["mu"],ratio=ratio)
