# WHY: Inspect parameter statistics and output-row similarities without running the network.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("arrays:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std/min/max", a.mean(), a.std(), a.min(), a.max())
F=np.asarray(W["fc2_w"])
K=np.asarray(W["known_units"]).astype(int)
print("known",K)
print("fc2 biases", W["fc2_b"])
print("fc2 row norms", np.linalg.norm(F,axis=1))
C=F@F.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("fc2 cosines\n", C)
print("fc2 centered-row correlation\n",np.corrcoef(F))
np.savez("/work/weight_geometry.npz", F=F, known=K)
