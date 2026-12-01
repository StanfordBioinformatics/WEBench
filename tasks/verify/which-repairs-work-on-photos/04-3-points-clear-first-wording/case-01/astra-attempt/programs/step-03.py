# WHY: Compare candidate weight tensors and their biases, without computing activations or outputs.
import numpy as np
H = np.load("/work/heads.npz")
A, B = H["A"], H["B"]
D1 = np.array([H[f"D1_{j}"] for j in range(10)])
D2 = np.array([H[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=3, suppress=True, linewidth=180)
for name, Ds in [("D1", D1), ("D2", D2)]:
    F = Ds.reshape(10,-1)
    print(name, "cosines\n", F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
    print(name, "pairwise distances\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
print("source fc2 biases",B[:,-1])
print("source fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("source fc1 bias range",A[:,-1].min(),A[:,-1].max(),"norm",np.linalg.norm(A[:,-1]))
for j in range(10):
    A1,B1 = A+D1[j],B+D2[j]
    print("\n", j, "D1 weight,bias norms",np.linalg.norm(D1[j,:,:-1]),np.linalg.norm(D1[j,:,-1]),
          "D2 weight,bias norms",np.linalg.norm(D2[j,:,:-1]),np.linalg.norm(D2[j,:,-1]))
    print("fc2 biases",B1[:,-1])
    print("fc2 row norms",np.linalg.norm(B1[:,:-1],axis=1))
    print("D2 rows",np.linalg.norm(D2[j],axis=1))
    if np.linalg.matrix_rank(D1[j],tol=1e-5)==1:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print("D1 rank1 right: bias",v[0,-1],"weight range",v[0,:-1].min(),v[0,:-1].max(),
              "largest entries", np.argsort(np.abs(v[0]))[-10:])
        print("D1 left range",u[:,0].min(),u[:,0].max())
