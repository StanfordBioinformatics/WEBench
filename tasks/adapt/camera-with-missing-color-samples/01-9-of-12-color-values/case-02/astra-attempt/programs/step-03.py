# WHY: Construct a covariance-based camera inverse from supplied weights,
# fold it into conv1, and verify matrix identities without evaluating a network.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/covariance_analysis.npz")
F = D["conv1_w"].reshape(96,12)
Sigma = T["full"]
mu = T["mu_full"]

S = np.zeros((12,12), dtype=np.float64)
for a in range(2):
    for b in range(2):
        site = 2*a+b
        for k in range(3):
            for c in range(3):
                S[k*4+site,c*4+site] = D["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.linalg.norm(S,axis=1)>0)
A = S[active]
V = A @ Sigma @ A.T
R = np.linalg.solve(V, A @ Sigma).T
B = np.zeros((12,12), dtype=np.float64)
B[:,active] = R
d = 2*(S @ np.ones(12)-np.ones(12))
offset = mu-B@(S@mu+d)
Fnew = F@B

answer = {k: np.array(D[k],dtype=np.float64,copy=True)
          for k in D.files if k != "cam_resp"}
answer["conv1_w"] = Fnew.reshape(96,3,2,2)
answer["bn1_mean"] = D["bn1_mean"] - F@offset
np.savez("/work/answer.npz", **answer)
np.savez("/work/adaptation_algebra.npz",
         S=S, A=A, B=B, mu=mu, Sigma=Sigma, d=d, offset=offset)

E = (np.eye(12)-B@S) @ Sigma @ (np.eye(12)-B@S).T
channel_error = np.einsum("oi,ij,oj->o",F,E,F)
relative_error = channel_error/D["bn1_var"]
np.set_printoptions(precision=8,suppress=True,linewidth=140)
print("Camera rank:", np.linalg.matrix_rank(S))
print("Observed covariance condition number:", np.linalg.cond(V))
print("Measurement preservation error:", np.max(np.abs(A@R-np.eye(9))))
print("Residual covariance eigenvalues:", np.linalg.eigvalsh(E))
print("Fraction of cell variance unobserved:", np.trace(E)/np.trace(Sigma))
print("Expected reconstruction MSE per standardised coordinate:\n",
      np.diag(E).reshape(3,2,2))
print("Relative conv1 variance loss percentiles [0,25,50,75,90,100]:",
      np.percentile(relative_error,[0,25,50,75,90,100]))
print("Mean relative conv1 variance loss:", relative_error.mean())
print("Mean identity residual:",
      np.max(np.abs(Fnew@(S@mu+d)-answer["bn1_mean"]-(F@mu-D["bn1_mean"]))))
print("Largest adapted conv1 weight:", np.max(np.abs(Fnew)))
print("Unchanged arrays:", sum(np.array_equal(answer[k],D[k]) for k in answer), "of", len(answer))
print("Saved /work/answer.npz")
