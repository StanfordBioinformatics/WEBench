# WHY: Solve linear equations in the supplied population moments and inspect identifiability.
import numpy as np
A = np.asarray(W["W1"])
t = np.asarray(W["m1"]) - np.asarray(W["b1"])
mu, _, rank_mu, sv_mu = np.linalg.lstsq(A, t, rcond=None)
pairs = [(i,j) for i in range(12) for j in range(i,12)]
D = np.column_stack([A[:,i]*A[:,j]*(1 if i == j else 2) for i,j in pairs])
s, _, rank_cov, sv_cov = np.linalg.lstsq(D, np.asarray(W["v1"]), rcond=None)
Sigma = np.zeros((12,12))
for q,(i,j) in zip(s,pairs):
    Sigma[i,j] = Sigma[j,i] = q
print("Mean rank and singular values:", rank_mu, sv_mu)
print("Mean residual max:", np.max(np.abs(A@mu-t)))
print("Covariance rank:", rank_cov, "of", len(pairs))
print("Covariance singular values:", sv_cov)
print("Variance residual max:", np.max(np.abs(D@s-W["v1"])))
print("Sigma eigenvalues:", np.linalg.eigvalsh(Sigma))
print("mu:", mu)
print("Sigma:", Sigma)
np.savez("/work/linear_solution.npz", mu=mu, Sigma=Sigma, D=D, pairs=np.array(pairs))
