# WHY: Analyze weight-only low-rank geometry; no inputs, activations, or network behavior are used.
import numpy as np
A = np.asarray(W["fc1_w"])
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc1_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
U,s,_ = np.linalg.svd(A, full_matrices=False)
print("fc1 singular values:", s[:30])
print("fc2 singular values:", np.linalg.svd(V,compute_uv=False))
print("fc2 mean by fc1-row-mean quartile:")
for ids in np.array_split(np.argsort(A.mean(axis=1)),4):
    print("incoming mean range", A[ids].mean(axis=1).min(), A[ids].mean(axis=1).max())
    print(V[:,ids].mean(axis=1))
print("\nResidual means orthogonal to leading incoming-weight singular vectors:")
ones = np.ones(128)
for k in [0,1,2,3,4,6,8,10,12,16,20,24,32,48,64]:
    q = ones-U[:,:k]@(U[:,:k].T@ones)
    print(k, "remaining constant direction", np.linalg.norm(q),
          "coefficients", V@q/(q@q))
print("\nMeans after removing fc2 row-centered covariance modes:")
Vc = V - V.mean(axis=0,keepdims=True)
print("V @ leading incoming PCs:\n", V@U[:,:12])
print("\nIncoming norm for each output's largest 10 weights:")
for j in range(12):
    ids = np.argsort(V[j])[-10:]
    print(j, "fc2", np.round(V[j,ids],4),
          "fc1 means", np.round(A[ids].mean(axis=1),4),
          "fc1 norms", np.round(np.linalg.norm(A[ids],axis=1),4))
