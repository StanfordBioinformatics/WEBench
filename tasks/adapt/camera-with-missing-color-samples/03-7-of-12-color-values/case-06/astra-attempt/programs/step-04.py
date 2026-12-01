# WHY: Construct an analytic covariance-conditioned camera inverse and fold it
# into the first layer; all calculations use only supplied weight tensors.
import numpy as np
Z = np.load("/work/source_arrays.npz")
P = np.load("/work/moments_relative.npz")
K = Z["conv1_w"].reshape(96,12)
H, S = P["H"], P["S"]
T = np.kron(np.eye(3),H)
Cm = np.zeros((12,12))
for m in range(4):
    idx = np.array([m,m+4,m+8])
    Cm[np.ix_(idx,idx)] = S[m]
C = T.T @ Cm @ T
mu = np.repeat(P["mu"],4)
A = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                A[4*k+2*a+b,4*c+2*a+b] = Z["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.linalg.norm(A,axis=1)>0)
Ao = A[active]
L = np.zeros((12,12))
L[:,active] = np.linalg.solve(Ao @ C @ Ao.T, Ao @ C).T
d = 2*(A @ np.ones(12)-np.ones(12))
bias = mu - L @ (A @ mu+d)
Knew = K @ L
answer = {k:np.array(Z[k],dtype=np.float64) for k in Z.files if k!="cam_resp"}
answer["conv1_w"] = Knew.reshape(96,3,2,2)
answer["bn1_mean"] = Z["bn1_mean"] - K @ bias
np.savez("/work/answer.npz", **answer)
np.savez("/work/reconstruction.npz",A=A,C=C,L=L,mu=mu,bias=bias,d=d)

N = np.eye(12)-L@A
E = N @ C @ N.T
lost = np.einsum("oi,ij,oj->o", K,E,K)
total = np.einsum("oi,ij,oj->o",K,C,K)
print("Camera rank:",np.linalg.matrix_rank(A))
print("Covariance minimum eigenvalue:",np.linalg.eigvalsh(C).min())
print("Observation-space inverse residual:",np.linalg.norm(Ao @ L[:,active]-np.eye(7)))
print("Predicted pixel variance lost:",np.trace(E)/np.trace(C))
print("Predicted conv1 variance lost, aggregate:",lost.sum()/total.sum())
print("Per-channel lost variance fraction quantiles:",np.quantile(lost/total,[0,.25,.5,.75,.9,1]))
print("BN-normalized RMS reconstruction error:",np.sqrt(np.mean(lost/(Z["bn1_var"]+1e-5))))
print("Reconstruction operator norm:",np.linalg.norm(L,2))
print("Largest new weight:",np.abs(Knew).max())
print("Largest BN1 mean magnitude:",np.abs(answer["bn1_mean"]).max())
print("Saved",len(answer),"arrays to /work/answer.npz")
