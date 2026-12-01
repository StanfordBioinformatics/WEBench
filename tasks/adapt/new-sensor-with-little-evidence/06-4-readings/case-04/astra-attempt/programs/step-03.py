# WHY: Compare source and deployment moments within each sensor plane and inspect input dependence using weights only.
import numpy as np
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
X, C, planes = e["deploy_x"], e["C"], e["planes"].astype(int)
m = X.mean(0)
S = np.cov(X, rowvar=False, ddof=1)
np.set_printoptions(precision=5, suppress=True, linewidth=180)
for b, ij in enumerate(planes):
    c = C[np.ix_(ij,ij)]
    ss = S[np.ix_(ij,ij)]
    ev, V = np.linalg.eigh(c)
    ev2, V2 = np.linalg.eigh(ss)
    d = np.arctan2(V2[1,-1],V2[0,-1])-np.arctan2(V[1,-1],V[0,-1])
    d = (d+np.pi/2)%np.pi-np.pi/2
    print("plane", b, ij)
    print("means source/deploy", s["mu"][ij], m[ij])
    print("cov source", c, "cov deploy", ss)
    print("eigenvalues source/deploy",ev,ev2, "angle delta(deg)",np.rad2deg(d), "trace gain",np.sqrt(np.trace(ss)/np.trace(c)))
print("W1 svd", np.linalg.svd(s["W1"],compute_uv=False))
print("W1 column norms",np.linalg.norm(s["W1"],axis=0))
print("b1",s["b1"])
print("W3 row norms",np.linalg.norm(s["W3"],axis=1))
print("W3 W2 W1 singular values",np.linalg.svd(s["W3"]@s["W2"]@s["W1"],compute_uv=False))
print("mu in plane eigenvectors")
for ij in planes:
    _,v=np.linalg.eigh(C[np.ix_(ij,ij)])
    print(v.T@s["mu"][ij])
