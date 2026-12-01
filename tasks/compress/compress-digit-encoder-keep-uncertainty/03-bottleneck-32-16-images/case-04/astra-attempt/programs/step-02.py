# WHY: Examine weight geometry and input summary statistics to design weighted SVDs.
import numpy as np
A = np.load("/work/source_arrays.npz")
W0, M, L, D1, D2 = [A[k] for k in ["W","M","L","D1","D2"]]
X = A["X_cal"]
m = X.mean(0)
C = (X-m).T @ (X-m)/len(X)
print("M row norms:", np.linalg.norm(M,axis=1))
print("L row norms:", np.linalg.norm(L,axis=1))
print("decoder latent column norms:", np.linalg.norm(D1,axis=0))
print("encoder column norm grid:\n", np.round(np.linalg.norm(W0,axis=0).reshape(8,8),3))
print("decoder output row norm grid:\n", np.round(np.linalg.norm(D2,axis=1).reshape(8,8),3))
print("encoder bias percentiles:",np.percentile(A["b"],[0,10,25,50,75,90,100]))
print("head singular values:",np.linalg.svd(np.vstack([M,L]),compute_uv=False))
v = .5*np.diag(C) + .325*m*(1-m) + .002
S = np.outer(m,m) + .25*C + .75*np.diag(v)
ev,Q = np.linalg.eigh(S)
B = W0 @ ((Q*np.sqrt(ev))@Q.T)
s = np.linalg.svd(B,compute_uv=False)
print("input-weighted singular values:", np.round(s,4))
print("weighted rank32 squared-tail fraction:", np.sum(s[32:]**2)/np.sum(s**2))
np.savez("/work/moments.npz",mean=m,cov=C,variance_prior=v,second_moment=S)
