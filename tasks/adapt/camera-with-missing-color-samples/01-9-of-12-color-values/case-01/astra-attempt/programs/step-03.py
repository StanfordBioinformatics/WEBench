# WHY: Construct an analytic covariance-based camera inverse from supplied weights,
# fold it into conv1, and measure algebraic reconstruction error without running a network.
import numpy as np
D = np.load("/work/moment_analysis.npz")
C, mu, S = D["C"], D["mean"], D["cov"]
R = np.asarray(W["cam_resp"])
M = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[k*4+a*2+b,c*4+a*2+b] = R[a,b,k,c]
active = np.flatnonzero(np.linalg.norm(M,axis=1)>0)
A = M[active]
V = A @ S @ A.T
K = np.zeros((12,12))
K[:,active] = np.linalg.solve(V,A@S).T
d = 2*(M@np.ones(12)-np.ones(12))
Cnew = C @ K
out = {name:np.array(value,dtype=np.float64,copy=True)
       for name,value in W.items() if name!="cam_resp"}
out["conv1_w"] = Cnew.reshape(96,3,2,2)
out["bn1_mean"] = np.asarray(W["bn1_mean"]) - C@mu + Cnew@(d+M@mu)
np.savez("/work/answer.npz",**out)
np.savez("/work/camera_design.npz",M=M,A=A,K=K,d=d,mu=mu,S=S,active=active)
E = np.eye(12)-K@M
Se = E@S@E.T
loss = np.einsum("oi,ij,oj->o",C,Se,C)
frac = loss/np.asarray(W["bn1_var"])
print("Active camera rows:",active)
print("Observed covariance condition number:",np.linalg.cond(V))
print("Observation consistency max error:",np.max(np.abs(A@K[:,active]-np.eye(9))))
print("Unrecoverable input covariance eigenvalues:",np.linalg.eigvalsh(Se))
print("Input residual variance / total variance:",np.trace(Se)/np.trace(S))
print("Conv1 fractional variance lost percentiles [0,25,50,75,90,100]:",
      np.percentile(frac,[0,25,50,75,90,100]))
print("Mean fractional conv1 variance lost:",frac.mean())
print("Adapted conv1 max absolute weight:",np.max(np.abs(Cnew)))
print("Adapted bn1_mean range:",out["bn1_mean"].min(),out["bn1_mean"].max())
print("Changed tensors:",[name for name in out if not np.array_equal(out[name],W[name])])
print("Saved",len(out),"arrays to /work/answer.npz")
