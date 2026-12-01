# WHY: Recover patch mean/covariance information from weights and stored BN statistics only.
import numpy as np
from scipy.optimize import least_squares
D = np.load("/work/source_arrays.npz")
A = D["conv1_w"].reshape(96,12)
m = D["bn1_mean"]
v = D["bn1_var"]
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],dtype=float)/2
Q = np.kron(np.eye(3), H.T)
B = (A @ Q).reshape(96,3,4)
mu = np.linalg.lstsq(A.reshape(96,3,4).sum(2),m,rcond=None)[0]
mu12 = np.linalg.lstsq(A,m,rcond=None)[0]
print("stationary standardized RGB mean:",mu)
print("unrestricted cell mean:",mu12.reshape(3,2,2))
print("mean RMS errors stationary/free:",np.sqrt(np.mean((A@np.repeat(mu,4)-m)**2)),
      np.sqrt(np.mean((A@mu12-m)**2)), "BN mean RMS:",np.sqrt(np.mean(m*m)))
pairs = [(c,d) for c in range(3) for d in range(c,3)]
design = np.column_stack([(1 if c==d else 2)*B[:,c,s]*B[:,d,s]
                          for s in range(4) for c,d in pairs])
weights = 1/(v+0.03*np.median(v))
z = np.linalg.lstsq(design*weights[:,None],v*weights,rcond=None)[0]
K = np.zeros((4,3,3))
for s in range(4):
    for j,(c,d) in enumerate(pairs):
        K[s,c,d]=K[s,d,c]=z[6*s+j]
print("design condition:",np.linalg.cond(design*weights[:,None]))
for s in range(4):
    print("mode",s,"covariance\n",K[s],"\neigenvalues",np.linalg.eigvalsh(K[s]))
pred = design@z
print("covariance fit relative RMS:",np.sqrt(np.mean(((pred-v)*weights)**2)))
print("ratios predicted/stored quantiles:",np.quantile(pred/v,[0,.1,.25,.5,.75,.9,1]))
print("variance quantiles:",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
R = D["cam_resp"]
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                M[k*4+s,c*4+s]=R[a,b,k,c]
live=np.flatnonzero(np.linalg.norm(M,axis=1))
print("active measurement rows:",live)
print("constant-colour response singular values:",
      np.linalg.svd(M[live]@np.kron(np.eye(3),np.ones((4,1))),compute_uv=False))
np.savez("/work/patch_statistics_initial.npz",mu=mu,mu12=mu12,H=H,Q=Q,
         B=B,design=design,weights=weights,K=K,M=M,live=live)
