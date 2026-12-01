# WHY: Inspect edit structure and target-versus-competitor weight changes without running any network.
import numpy as np
print("W keys:", list(W.keys()))
targets = [1,12,19,16,3,6,7,14,5,13]
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    other = np.arange(20) != c
    R = D[c] - D[other]
    s = np.linalg.svd(D, compute_uv=False)
    print("\nEDIT",j,"target",c)
    print("row norms:",np.round(np.linalg.norm(D,axis=1),6))
    print("singular values:",np.round(s[:8],6))
    print("target min/max/mean:",D[c].min(),D[c].max(),D[c].mean())
    print("margin delta entries min/max; positive/negative/zero fractions:",
          R.min(),R.max(), np.mean(R>1e-12),np.mean(R < -1e-12),np.mean(np.abs(R)<=1e-12))
    print("alignment with fc2:",np.sum(D*F),"target alignment:",D[c]@F[c])
