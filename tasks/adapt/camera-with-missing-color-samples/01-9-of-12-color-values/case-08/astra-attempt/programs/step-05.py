# WHY: Construct the analytic covariance-weighted camera inverse and fold it into weights.
# Diagnostics are matrix identities and covariance calculations, not network evaluations.
import numpy as np
W = dict(np.load("/work/source_weights.npz"))
mom = np.load("/work/patch_moments.npz")
mu, C = mom["mu"], mom["C"]
A = W["conv1_w"].reshape(96,12)
M = np.zeros((12,12),dtype=np.float64)
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = W["cam_resp"][a,b,k,c]
observed = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
B = M[observed]
# K minimizes expected squared patch error for the recovered mean and covariance.
K = np.zeros((12,12),dtype=np.float64)
K[:,observed] = np.linalg.solve(B@C@B.T, B@C).T
d = 2*(M@np.ones(12)-np.ones(12))
offset = mu - K@(M@mu+d)
new = {k: np.array(v,dtype=np.float64,copy=True)
       for k,v in W.items() if k!="cam_resp"}
new["conv1_w"] = (A@K).reshape(96,3,2,2)
new["bn1_mean"] = W["bn1_mean"]-A@offset
np.savez("/work/answer.npz",**new)
np.savez("/work/correction_design.npz",M=M,K=K,offset=offset,mu=mu,C=C,d=d)
E = C-K@M@C
E = (E+E.T)/2
residual_var = np.einsum("oi,ij,oj->o",A,E,A)
fractions = residual_var/W["bn1_var"]
print("Camera rank:",np.linalg.matrix_rank(M))
print("Observed-measurement preservation error:",np.max(np.abs(M@K@M-M)))
print("Observed affine-offset preservation error:",np.max(np.abs(M@offset+M@K@d)))
print("Reconstruction projector identity error:",np.max(np.abs((K@M)@(K@M)-K@M)))
print("Moment-model raw-pixel RMS reconstruction error:",np.sqrt(np.trace(E)/12)/4)
print("First-layer residual variance fractions [min, median, mean, max]:",
      np.min(fractions),np.median(fractions),np.mean(fractions),np.max(fractions))
print("Largest absolute new conv1 weight:",np.max(np.abs(new["conv1_w"])))
print("Changed arrays:",[k for k in new if not np.array_equal(new[k],W[k])])
print("Saved arrays:",len(new))
assert len(new)==35
assert all(x.dtype==np.float64 and np.all(np.isfinite(x)) and np.max(np.abs(x))<=1e6
           for x in new.values())
assert all(np.min(new[f"bn{i}_var"])>=0 for i in range(1,7))
