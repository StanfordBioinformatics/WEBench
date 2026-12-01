# WHY: Invert the first-layer Gaussian mean and variance equations and test identifiability.
import numpy as np
from scipy.linalg import svd
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
m = np.asarray(W["m1"])
v = np.asarray(W["v1"])
mu, _, _, _ = np.linalg.lstsq(A, m-b, rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs])
U, s, Vt = svd(D, full_matrices=True)
theta = np.linalg.lstsq(D, v, rcond=None)[0]
Sigma = np.zeros((12,12))
for t,(i,j) in zip(theta,pairs):
    Sigma[i,j] = Sigma[j,i] = t
print("W keys:", list(W.keys()))
print("W1 singular values:", np.linalg.svd(A,compute_uv=False))
print("Variance design singular values:", s)
print("mu:",mu)
print("Mean residual max:", np.max(np.abs(A@mu+b-m)))
print("Variance residual max:", np.max(np.abs(D@theta-v)))
print("Sigma:\n", Sigma)
print("Sigma eigenvalues:",np.linalg.eigvalsh(Sigma))
np.savez("/work/first_layer.npz",mu=mu,Sigma=Sigma,D=D,s=s,Vt=Vt,theta=theta)
