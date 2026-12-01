# WHY: Analyze pairwise moments and weight-only sensitivity geometry, without computing outputs or activations.
import numpy as np
S = np.load("/work/source.npz")
C = np.load("/work/source_cov.npy")
pairs = S["planes"].astype(int)
D = S["deploy_x"]
V = np.cov(D, rowvar=False, bias=False)
m = D.mean(0)
for b, ids in enumerate(pairs):
    c = C[np.ix_(ids,ids)]
    v = V[np.ix_(ids,ids)]
    ec, uc = np.linalg.eigh(c)
    ev, uv = np.linalg.eigh(v)
    ac = np.arctan2(uc[1,-1],uc[0,-1])
    av = np.arctan2(uv[1,-1],uv[0,-1])
    angle = (av-ac+np.pi/2)%np.pi-np.pi/2
    print("pair",b,ids,"source eigenvalues",ec,"sample eigenvalues",ev,
          "axis angle difference",angle,"trace gain",np.sqrt(np.trace(v)/np.trace(c)),
          "source mean",S["mu"][ids],"deployment mean",m[ids])
for name, M in [("W1",S["W1"]),("W1 P",S["W1"]@S["P"]),
                ("W3 W2 W1",S["W3"]@S["W2"]@S["W1"])]:
    _, sv, vh = np.linalg.svd(M,full_matrices=False)
    print(name, "singular values",sv)
    print("pair energies", [np.linalg.norm(M[:,ids])**2 for ids in pairs])
print("layer norms", [np.linalg.norm(S[k],axis=1) for k in ["W1","W2","W3"]])
