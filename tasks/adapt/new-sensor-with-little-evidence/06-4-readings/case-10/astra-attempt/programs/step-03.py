# WHY: Compare pairwise source/deployment summary statistics and weight-derived directional sensitivities; no network evaluation.
import numpy as np
s = np.load("/work/source.npz")
e = np.load("/work/evidence.npz")
C, X, planes = e["C"], e["deploy_x"], e["planes"].astype(int)
m = X.mean(axis=0)
S = np.cov(X, rowvar=False, ddof=1)
B = s["W1"] @ s["P"]
T = s["W3"] @ s["W2"] @ B
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    c = C[np.ix_(ix,ix)]
    v = S[np.ix_(ix,ix)]
    ec, uc = np.linalg.eigh(c)
    ev, uv = np.linalg.eigh(v)
    theta = np.arctan2(uv[1,1],uv[0,1])-np.arctan2(uc[1,1],uc[0,1])
    theta = (theta + np.pi/2) % np.pi - np.pi/2
    print("pair", b, ix, "source mu", s["mu"][ix], "new mean", m[ix])
    print("source C", c, "new S", v, sep="\n")
    print("eigenvalues", ec, ev, "axis angle difference (deg)", np.rad2deg(theta))
    print("directional W1 strengths (per source std)", np.linalg.norm(B[:,ix] @ uc,axis=0)*np.sqrt(ec))
    print("directional weight-product strengths", np.linalg.norm(T[:,ix] @ uc,axis=0)*np.sqrt(ec))
np.savez("/work/moments.npz", mean=m, covariance=S, scatter=3*S)
