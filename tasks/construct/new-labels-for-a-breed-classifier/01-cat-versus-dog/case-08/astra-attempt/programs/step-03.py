# WHY: Analyze singular components and layer alignment using weights only; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
A = np.asarray(W["fc2_w"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
Ac = A - A.mean(0)
q = np.r_[np.full(6,1/6), np.full(14,-1/14)]
v = q @ A
U, s, Vt = np.linalg.svd(Ac, full_matrices=False)
print("component, singular value, species overlap, fraction of contrast energy, fc1 backprojection norm")
for i in range(19):
    print(i, s[i], U[:,i]@q, ((U[:,i]@q)*s[i])**2/(v@v),
          np.linalg.norm(Vt[i]@F))
print("First 8 left singular vectors by breed:\n",U[:,:8])
print("Mean head row norm:",np.linalg.norm(A.mean(0)))
print("Contrast sum:",v.sum())
print("Mean head row versus contrast cosine:",
      A.mean(0)@v/(np.linalg.norm(A.mean(0))*np.linalg.norm(v)))
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False)[::8])
print("Norm contrast backprojection:",np.linalg.norm(v@F))
print("Norms head singular-vector backprojections:\n", np.linalg.norm(Vt@F,axis=1))
