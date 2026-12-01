# WHY: Measure weight sensitivity along covariance axes without evaluating any network on inputs.
import numpy as np
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C, planes = E["C"], E["planes"].astype(int)
V = S["W1"] @ S["P"]
T = S["W3"] @ S["W2"] @ V
T -= T.mean(axis=0)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for b, ij in enumerate(planes):
    ev, U = np.linalg.eigh(C[np.ix_(ij,ij)])
    print("pair", b, "eigenvalues",ev)
    print(" W1 raw-axis energies",np.sum((V[:,ij]@U)**2,axis=0))
    print(" path-product raw-axis energies",np.sum((T[:,ij]@U)**2,axis=0))
    print(" path-product variance energies",np.sum((T[:,ij]@U)**2,axis=0)*ev)
print("bias norms",*[np.linalg.norm(S[k]) for k in ["b1","b2","b3"]])
print("W1 biases",S["b1"])
print("path product singular values",np.linalg.svd(T,compute_uv=False))
