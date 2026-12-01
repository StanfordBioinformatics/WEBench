# WHY: Analyze covariance constraints and repeated weight directions; verify analytic hidden means against m2.
import numpy as np
from scipy.special import ndtr
A = W["W1"]
s = np.load("/work/moment_setup.npz")
D, ii, jj = s["D"], s["ii"], s["jj"]
U, sv, Vh = np.linalg.svd(D, full_matrices=True)
rank = np.sum(sv > sv[0]*1e-12)
q0 = np.linalg.lstsq(D, W["v1"], rcond=1e-12)[0]
S0 = np.zeros((12,12)); S0[ii,jj] = q0; S0[jj,ii] = q0
N = Vh[rank:].T
B = np.zeros((N.shape[1],12,12))
B[:,ii,jj] = N.T; B[:,jj,ii] = N.T
print("singular values D", sv)
print("first variance residual", np.max(np.abs(D @ q0 - W["v1"])))
print("minimum-norm covariance eigenvalues", np.linalg.eigvalsh(S0))
print("nullspace dimension", N.shape[1])
An = A / np.linalg.norm(A, axis=1, keepdims=True)
groups = []
for i in range(48):
    for group in groups:
        if abs(An[i] @ An[group[0]]) > 1-1e-12:
            group.append(i); break
    else:
        groups.append([i])
print("collinear groups", groups)
print("W1 singular values", np.linalg.svd(A, compute_uv=False))
g, be = W["g1"], W["be1"]
a = be / g
p = np.exp(-a*a/2)/np.sqrt(2*np.pi)
eh = g * (p + a*ndtr(a))
eh2 = g*g * ((1+a*a)*ndtr(a)+a*p)
print("second mean residual", np.max(np.abs(W["W2"] @ eh + W["b2"] - W["m2"])))
print("hidden variance range", (eh2-eh*eh).min(), (eh2-eh*eh).max())
np.savez("/work/cov_setup.npz", mu=s["mu"], q0=q0, N=N, S0=S0, B=B,
         groups=np.array([x[0] for x in groups],dtype=int))
