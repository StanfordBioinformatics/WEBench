# WHY: Derive and fold a covariance-based camera inverse into conv1 and its BN offset.
# This uses only supplied weights and algebraic moment constraints.
import numpy as np
D = np.load("/work/source_arrays.npz")
M = np.load("/work/moment_analysis.npz")
C = M["C_full"]
mu = M["mu_full"]
cam = D["cam_resp"]
A = np.zeros((12,12))
for i in range(2):
    for j in range(2):
        site = 2*i+j
        for k in range(3):
            for c in range(3):
                A[4*k+site,4*c+site] = cam[i,j,k,c]
active = np.flatnonzero(np.any(A != 0,axis=1))
B = A[active]
R = np.zeros((12,12))
R[:,active] = np.linalg.solve(B@C@B.T, B@C).T
d = 2*A@np.ones(12)-2*np.ones(12)
b = mu-R@(A@mu+d)
w = D["conv1_w"].reshape(96,12)

answer = {k:D[k].copy() for k in D.files if k!="cam_resp"}
answer["conv1_w"] = (w@R).reshape(96,3,2,2)
answer["bn1_mean"] = D["bn1_mean"]-w@b
np.savez("/work/answer.npz",**answer)
np.savez("/work/reconstruction.npz", A=A, R=R, b=b, C=C, mu=mu, d=d)

retained = R@A@C@A.T@R.T
lost = (C-retained+C.T-retained.T)/2
v0 = np.einsum("oi,ij,oj->o",w,C,w)
v1 = np.einsum("oi,ij,oj->o",w,retained,w)
np.set_printoptions(precision=7,suppress=True,linewidth=150)
print("Camera rank:",len(active))
print("Camera consistency error ||A R A - A||:",np.max(np.abs(A@R@A-A)))
print("Missing covariance eigenvalues:",np.linalg.eigvalsh(lost))
print("Prior-estimated reconstruction pixel MSE:",np.trace(lost)/(12*16))
print("Retained conv1 variance fraction quantiles:",
      np.quantile(v1/v0,[0,.05,.1,.25,.5,.75,.9,1]))
print("BN1 gamma quantiles:",np.quantile(D["bn1_g"],[0,.1,.5,.9,1]))
print("BN1 beta quantiles:",np.quantile(D["bn1_b"],[0,.1,.5,.9,1]))
print("Largest reconstruction coefficient:",np.max(np.abs(R)))
print("Largest changed conv1 coefficient:",np.max(np.abs(answer["conv1_w"])))
print("Saved /work/answer.npz")
