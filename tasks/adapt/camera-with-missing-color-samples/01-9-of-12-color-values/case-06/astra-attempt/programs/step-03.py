# WHY: Build a noise-free linear conditional estimator from supplied weight
# moments, then analytically fold it into conv1 and bn1. No network is run.
import numpy as np
S = np.load("/work/source_weights.npz")
F = S["conv1_w"].reshape(96,12)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([F[:,i]*F[:,j]*(1 if i==j else 2) for i,j in pairs])
theta = np.linalg.lstsq(D, S["bn1_var"], rcond=None)[0]
Sigma = np.zeros((12,12))
for z,(i,j) in enumerate(pairs):
    Sigma[i,j] = Sigma[j,i] = theta[z]
mu = np.linalg.lstsq(F, S["bn1_mean"], rcond=None)[0]
assert np.linalg.eigvalsh(Sigma).min() > 0

# Standardized camera equation: x_camera = A x_photo + d.
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                A[4*k+s,4*c+s] = S["cam_resp"][a,b,k,c]
d = 2*(A@np.ones(12)-np.ones(12))
active = np.flatnonzero(np.any(A != 0,axis=1))
T = A[active]
V = T@Sigma@T.T
R = np.zeros((12,12))
R[:,active] = np.linalg.solve(V, T@Sigma).T
offset = mu-R@(A@mu+d)

candidate = {k:np.array(S[k],dtype=np.float64) for k in S.files if k != "cam_resp"}
candidate["conv1_w"] = (F@R).reshape(96,3,2,2)
candidate["bn1_mean"] = S["bn1_mean"]-F@offset
np.savez("/work/answer.npz", **candidate)
np.savez("/work/reconstruction.npz",A=A,d=d,R=R,offset=offset,mu=mu,Sigma=Sigma)

E = Sigma-R@A@Sigma
E = (E+E.T)/2
out_error_var = np.einsum("oi,ij,oj->o",F,E,F)
out_var = np.einsum("oi,ij,oj->o",F,Sigma,F)
print("Full moment-map condition number:",np.linalg.cond(D))
print("Mean tensor residual RMS:",np.sqrt(np.mean((F@mu-S["bn1_mean"])**2)))
print("Measured covariance condition number:",np.linalg.cond(V))
print("Measurement-preservation coefficient error:",np.max(np.abs(A@R@A-A)))
print("Measurement-preservation offset error:",np.max(np.abs(A@offset+A@R@d)))
print("Inferred RGB reconstruction RMS error in [0,1] pixel units:\n",
      np.sqrt(np.maximum(np.diag(E),0)).reshape(3,2,2)/4)
print("Conv1 unexplained variance fraction, min/median/90th/max:",
      np.quantile(out_error_var/out_var,[0,.5,.9,1]))
print("Largest absolute adapted conv1 weight:",np.max(np.abs(candidate["conv1_w"])))
print("Largest absolute adapted bn1 mean:",np.max(np.abs(candidate["bn1_mean"])))
print("Saved",len(candidate),"float64 arrays to /work/answer.npz")
