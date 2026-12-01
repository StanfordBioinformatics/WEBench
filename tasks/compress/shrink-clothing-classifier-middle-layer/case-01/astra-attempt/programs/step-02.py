# WHY: Analyze weight products, sign structure, and low-rank metrics without computing activations.
import numpy as np
w = np.load("/work/source_weights.npz")
W1, M, C = w["W1"], w["W2"], w["W3"]
Cc = C-C.mean(axis=0, keepdims=True)
for name, mat in [("centered W3", Cc), ("W3c W2", Cc@M),
                  ("W2 W1", M@W1), ("W3c W2 W1", Cc@M@W1)]:
    s = np.linalg.svd(mat, compute_uv=False)
    print(name, "singular values", s[:24], "rank6 energy", np.sum(s[:6]**2)/np.sum(s*s))
print("W2 row sums percentiles", np.percentile(M.sum(1), [0,10,25,50,75,90,100]))
print("W2 col sums percentiles", np.percentile(M.sum(0), [0,10,25,50,75,90,100]))
print("W2 positive fractions", np.percentile((M>0).mean(1), [0,10,25,50,75,90,100]))
print("W3c column norms", np.percentile(np.linalg.norm(Cc,axis=0), [0,10,25,50,75,90,100]))
print("W3 class Gram\n", np.round(Cc@Cc.T,3))
U,s,Vt=np.linalg.svd(M,full_matrices=False)
print("mode, strength, output coupling, input coupling, row-sum coupling")
for i in range(20):
    print(i, s[i], np.linalg.norm(Cc@U[:,i]), np.linalg.norm(Vt[i]@W1), Vt[i].sum())
for name, G in [("input Gram", W1@W1.T),
                ("output Gram", Cc.T@Cc)]:
    e=np.linalg.eigvalsh(G)
    print(name, "top eigenvalues",e[-16:][::-1])
print("per class W3 sum", C.sum(1))
print("first-layer row norm", np.percentile(np.linalg.norm(W1,axis=1),[0,25,50,75,100]))
