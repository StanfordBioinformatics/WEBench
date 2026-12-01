# WHY: Analyze within-pair contrast subspaces using weight decompositions only.
import numpy as np
V = np.asarray(W["fc2_w"])
V -= V.mean(axis=0, keepdims=True)
R = np.asarray(W["redirect"], dtype=int)
F = np.asarray(W["fc1_w"])
S = (V[R[:,0]] + V[R[:,1]])/2
D = (V[R[:,0]] - V[R[:,1]])/2
U, sv, VT = np.linalg.svd(D, full_matrices=False)
P = np.eye(128) - VT.T@VT
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("contrast singular values:", sv)
print("centroid singular values:", np.linalg.svd(S,compute_uv=False))
print("centroid/contrast cosines:\n", S@D.T/np.outer(np.linalg.norm(S,axis=1), np.linalg.norm(D,axis=1)))
print("centroid norm retained after full contrast projection:", np.linalg.norm(S@P,axis=1)/np.linalg.norm(S,axis=1))
print("centroid norm retained for regularized projections:")
for ridge in [0.1,0.25,0.5,1.0]:
    Q = np.eye(128)-D.T@np.linalg.solve(D@D.T+ridge*np.eye(10),D)
    T = S@Q
    print(ridge, np.linalg.norm(T,axis=1)/np.linalg.norm(S,axis=1))
print("Frobenius projection ratios for fc1:", np.linalg.norm(P@F)/np.linalg.norm(F))
# Diagonal balance between incoming and outgoing weights is a structural diagnostic.
print("incoming squared norm minus outgoing squared norm percentiles:",
      np.quantile(np.sum(F*F,axis=1)-np.sum(V*V,axis=0), [0,.1,.25,.5,.75,.9,1]))
