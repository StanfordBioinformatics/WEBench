# WHY: Compute permitted weight spectra and calibration mean/covariance, without evaluating the network.
import numpy as np
s = np.load("/work/source_arrays.npz")
A, X = s["W"], s["X_cal"]
mean = X.mean(axis=0)
C = X.T @ X / len(X)
cov = C - np.outer(mean, mean)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Input means:\n", mean.reshape(8,8))
print("Input std:\n", np.sqrt(np.diag(cov)).reshape(8,8))
print("W singular values:\n", np.linalg.svd(A, compute_uv=False))
print("W column norms:\n", np.linalg.norm(A, axis=0).reshape(8,8))
print("Calibration second moment eigenvalues:", np.linalg.eigvalsh(C)[::-1][:20])
print("M row norms:", np.linalg.norm(s["M"],axis=1))
print("L row norms:", np.linalg.norm(s["L"],axis=1))
print("D1 column norms:", np.linalg.norm(s["D1"],axis=0))
print("M column norm percentiles:", np.percentile(np.linalg.norm(s["M"],axis=0),[0,10,25,50,75,90,100]))
print("L column norm percentiles:", np.percentile(np.linalg.norm(s["L"],axis=0),[0,10,25,50,75,90,100]))
np.savez("/work/statistics.npz", mean=mean, covariance=cov, second=C)
