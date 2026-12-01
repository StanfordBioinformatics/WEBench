# WHY: Construct an affine linear camera decoder from weight-derived patch moments,
# then fold it exactly into conv1 and BN1. No network is evaluated.
import numpy as np
S = dict(np.load("/work/source.npz"))
R = np.load("/work/cam_resp.npy")
mom = np.load("/work/weight_moments.npz")
mu, C = mom["mean"], mom["cov"]
A = S["conv1_w"].reshape(96,12)
M = np.zeros((12,12), dtype=np.float64)
for a in range(2):
    for b in range(2):
        site = 2*a+b
        for k in range(3):
            for c in range(3):
                M[4*k+site,4*c+site] = R[a,b,k,c]
active = np.flatnonzero(np.any(M != 0,axis=1))
Ma = M[active]
V = Ma@C@Ma.T
Da = np.linalg.solve(V, Ma@C).T
D = np.zeros((12,12), dtype=np.float64)
D[:,active] = Da
# Standardised camera coordinates obey x_camera = M x_photo + offset.
offset = 2*(M@np.ones(12)-np.ones(12))
intercept = mu - D@(M@mu + offset)
candidate = {k: np.array(v,dtype=np.float64,copy=True) for k,v in S.items()}
candidate["conv1_w"] = (A@D).reshape(96,3,2,2)
candidate["bn1_mean"] = S["bn1_mean"] - A@intercept
np.savez("/work/answer.npz", **candidate)
np.savez("/work/decoder.npz", M=M, decoder=D, intercept=intercept, offset=offset)

# Matrix-only checks of decoder consistency, affine folding, and residual covariance.
E = np.eye(12)-D@M
Ce = E@C@E.T
ev = np.einsum("ij,jk,ik->i", A, Ce, A)
origv = np.einsum("ij,jk,ik->i", A, C, A)
print("active camera channels", active)
print("observation covariance condition number", np.linalg.cond(V))
print("measurement consistency max error", np.max(np.abs(Ma@Da-np.eye(8))))
print("measurement intercept consistency max error",
      np.max(np.abs(Ma@intercept+offset[active])))
print("input residual variance / total variance", np.trace(Ce)/np.trace(C))
print("conv1 residual variance / total variance", ev.sum()/origv.sum())
print("per-filter relative residual variance percentiles",
      np.percentile(ev/origv,[0,25,50,75,90,95,100]))
print("first-layer affine linear identity max error",
      np.max(np.abs(candidate["conv1_w"].reshape(96,12)-A@D)))
print("first-layer affine constant identity max error",
      np.max(np.abs(-candidate["bn1_mean"]-(A@intercept-S["bn1_mean"]))))
print("largest absolute candidate entry",max(np.abs(v).max() for v in candidate.values()))
print("changed tensors",[k for k in candidate if not np.array_equal(candidate[k],S[k])])
print("saved /work/answer.npz with",len(candidate),"float64 arrays")
