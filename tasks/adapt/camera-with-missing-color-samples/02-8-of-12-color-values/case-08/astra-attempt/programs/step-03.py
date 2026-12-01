# WHY: Build the analytic minimum-variance cell reconstruction and fold its
# affine map into conv1 and BN1. All diagnostics use weights and covariance only.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/moment_analysis.npz")
C = T["Cfull"]
mu = T["mu_full"]
K = D["conv1_w"].reshape(96,12)

# Cell coordinates are flattened in C,H,W order.
M = np.zeros((12,12),dtype=np.float64)
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+s,4*c+s] = D["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.any(M != 0,axis=1))
O = M[active]
S = O@C@O.T
L = np.zeros((12,12),dtype=np.float64)
L[:,active] = np.linalg.solve(S,O@C).T

# Standardised camera coordinates satisfy x_camera = M x_photo + d.
d = 2*(M@np.ones(12)-np.ones(12))
offset = mu-L@(M@mu+d)
candidate = {name:np.array(D[name],dtype=np.float64,copy=True)
             for name in D.files if name != "cam_resp"}
candidate["conv1_w"] = (K@L).reshape(96,3,2,2)
candidate["bn1_mean"] = D["bn1_mean"]-K@offset
np.savez("/work/answer.npz",**candidate)
np.savez("/work/reconstruction.npz",M=M,L=L,offset=offset,C=C,mu=mu)

E = C-C@O.T@np.linalg.solve(S,O@C)
E = (E+E.T)/2
ev = np.einsum("ni,ij,nj->n",K,E,K)
ratios = ev/D["bn1_var"]
print("Observed-measurement inverse residual:",
      np.max(np.abs(O@L[:,active]-np.eye(len(active)))))
print("Fraction of input covariance lost:", np.trace(E)/np.trace(C))
print("First-layer variance-loss fractions [min, median, mean, max]:",
      np.min(ratios),np.median(ratios),np.mean(ratios),np.max(ratios))
print("RMS BN-scaled linear reconstruction error:",
      np.sqrt(np.mean(D["bn1_g"]**2*ev/(D["bn1_var"]+1e-5))))
print("Modified conv1 maximum magnitude:",np.max(np.abs(candidate["conv1_w"])))
print("Modified bn1_mean range:",
      np.min(candidate["bn1_mean"]),np.max(candidate["bn1_mean"]))
print("Saved arrays:",len(candidate))
print("Unchanged arrays:",[k for k in candidate if np.array_equal(candidate[k],D[k])])
assert len(candidate)==35
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           and np.max(np.abs(a)) <= 1e6 for a in candidate.values())
assert all(np.all(candidate[f"bn{k}_var"]>=0) for k in range(1,7))
