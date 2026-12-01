# WHY: Compare weight-only readout geometries, including algebraic products with preceding layers.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
unknown = [1,3,6,8,10]
known = [0,2,4,5,7,9,11]
def report(label, D):
    G = D @ D.T
    d = np.sqrt(np.diag(G))
    C = G / np.outer(d,d)
    print("\n",label, "norms:", np.linalg.norm(D,axis=1))
    print("rows unknown",unknown,"columns known",known)
    print(C[np.ix_(unknown,known)])
    print("whole cosine:\n", C)
report("centered fc2", F-F.mean(axis=0))
report("fc2 @ fc1", F @ A)
report("centered fc2 @ fc1", (F-F.mean(axis=0)) @ A)
report("positive fc2", np.maximum(F,0))
report("negative fc2", np.minimum(F,0))
D = F @ A
for layer in [6,5]:
    K = np.asarray(W[f"conv{layer}_w"])
    # Readout/kernel contraction, not application to an input or hidden activation.
    P = np.einsum("uo,oihw->uihw", D, K)
    report(f"kernel contraction through conv{layer}", P.reshape(12,-1))
    D = P.sum(axis=(2,3))
    report(f"spatially summed contraction through conv{layer}", D)
