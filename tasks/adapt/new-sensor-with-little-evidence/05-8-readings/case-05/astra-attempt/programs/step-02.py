# WHY: Analyze pairwise covariance geometry and weight-only sensitivity; no activations or outputs are computed.
import numpy as np
D = np.load("/work/source.npz")
M = np.load("/work/moments.npz")
C, S, m = M["C"], M["S"], M["m"]
pairs = D["planes"].astype(int)
for b, p in enumerate(pairs):
    c, s = C[np.ix_(p,p)], S[np.ix_(p,p)]
    ec, vc = np.linalg.eigh(c)
    es, vs = np.linalg.eigh(s)
    ac = np.arctan2(vc[1,-1], vc[0,-1])
    az = np.arctan2(vs[1,-1], vs[0,-1])
    th = (az-ac+np.pi/2) % np.pi-np.pi/2
    gain = np.sqrt(np.trace(np.linalg.solve(c, 
        np.array([[np.cos(th), np.sin(th)],[-np.sin(th), np.cos(th)]]) @ s @
        np.array([[np.cos(th), -np.sin(th)],[np.sin(th), np.cos(th)]])))/2)
    print("pair",b,p, "source eig",ec,"sample eig",es, "axis rotation",th,
          "moment gain",gain, "sample mean",m[p], "source mean",D["mu"][p])
for k in ["W1","W2","W3"]:
    a = D[k]
    print(k,"singular values", np.linalg.svd(a,compute_uv=False))
print("W1 row norms",np.linalg.norm(D["W1"],axis=1))
print("b1",D["b1"])
print("raw-input weight gram eig",np.linalg.eigvalsh((D["W1"]@D["P"]).T@(D["W1"]@D["P"])))
print("raw-input gram diagonal",np.diag((D["W1"]@D["P"]).T@(D["W1"]@D["P"])))
print("W3 row norms",np.linalg.norm(D["W3"],axis=1))
print("b3",D["b3"])
# Correlations across pairs indicate whether independent-pair inference is adequate.
B = np.zeros_like(C)
for p in pairs:
    B[np.ix_(p,p)] = C[np.ix_(p,p)]
print("relative cross-pair covariance norm",np.linalg.norm(C-B)/np.linalg.norm(C))
e,v=np.linalg.eigh(B)
Bi=(v/np.sqrt(e))@v.T
print("block-whitened source covariance",Bi@C@Bi)
