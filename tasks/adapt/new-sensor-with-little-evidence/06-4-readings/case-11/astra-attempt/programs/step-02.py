# WHY: Examine pairwise covariance geometry and weight directions, without computing activations.
import numpy as np
D = np.load("/work/source.npz")
P, mu, X = D["P"], D["mu"], D["deploy_x"]
C = np.linalg.inv(P) @ np.linalg.inv(P).T
S = np.cov(X, rowvar=False, bias=True)
pairs = D["planes"].astype(int)
np.set_printoptions(precision=5, suppress=True)
for b, ij in enumerate(pairs):
    Cb = C[np.ix_(ij,ij)]
    Sb = S[np.ix_(ij,ij)]
    ec, Uc = np.linalg.eigh(Cb)
    es, Us = np.linalg.eigh(Sb)
    a = np.arctan2(Us[1,-1],Us[0,-1])-np.arctan2(Uc[1,-1],Uc[0,-1])
    a = (a+np.pi/2)%np.pi-np.pi/2
    print("pair", b, ij, "source eig", ec, "deployment eig", es,
          "axis-angle delta", a, "mean", X.mean(0)[ij], "source mean", mu[ij])
e,U=np.linalg.eigh(C)
print("W1 energy along covariance eigenvectors:", np.sum((D["W1"] @ U)**2,axis=0))
print("raw-input weight energy along covariance eigenvectors:",
      np.sum((D["W1"] @ P @ U)**2,axis=0))
print("b1", D["b1"])
np.savez("/work/moments.npz", C=C, S=S, m=X.mean(0), pairs=pairs)
