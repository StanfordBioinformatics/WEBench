# WHY: Recover patch-moment information algebraically from supplied conv1 and BN1 weight arrays.
# This uses only weights; it does not evaluate a network or fit to input/output examples.
import numpy as np
S = np.load("/work/source.npz")
A = S["conv1_w"].reshape(96,12)
m = S["bn1_mean"]
v = S["bn1_var"]
mu, *_ = np.linalg.lstsq(A, m, rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
Q = np.stack([A[:,i]*A[:,j]*(1 if i == j else 2) for i,j in pairs],axis=1)
sv = np.linalg.svd(Q,compute_uv=False)
beta, *_ = np.linalg.lstsq(Q,v,rcond=None)
C = np.zeros((12,12))
for b,(i,j) in zip(beta,pairs):
    C[i,j]=C[j,i]=b
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("mean, C,H,W order:\n",mu.reshape(3,2,2))
print("relative mean-relation residual",np.linalg.norm(A@mu-m)/np.linalg.norm(m))
print("covariance-relation singular values range",sv[0],sv[-1])
print("relative variance-relation residual",np.linalg.norm(Q@beta-v)/np.linalg.norm(v))
print("covariance eigenvalues",np.linalg.eigvalsh(C))
print("covariance:\n",C)
# Summarize covariance by the four orthonormal spatial Haar modes.
H = np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)/2
B = np.kron(np.eye(3),H)
CH = B@C@B.T
for k in range(4):
    ids = np.arange(3)*4+k
    print("Haar mode",k,"RGB covariance:\n",CH[np.ix_(ids,ids)])
np.savez("/work/weight_moments.npz",mean=mu,cov=C)
