# WHY: Compare candidate weight edits, singular spectra, and output-row geometry without evaluating networks.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A = np.column_stack((W["fc1_w"], W["fc1_b"]))
B = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
for name, D in [("D1", D1), ("D2", D2)]:
    F = D.reshape(10,-1)
    print(name, "pairwise distances")
    print(np.linalg.norm(F[:,None]-F[None,:],axis=-1))
    print(name,"cosines")
    print((F@F.T)/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1)))
    print(name,"singular values")
    for j in range(10):
        print(j,np.linalg.svd(D[j],compute_uv=False)[:12])
print("source output rows norm",np.linalg.norm(B[:,:-1],axis=1))
print("source biases",B[:,-1])
for j in range(10):
    C = B+D2[j]
    print("candidate",j,"output row norms",np.linalg.norm(C[:,:-1],axis=1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
for j,k in [(0,1),(6,8),(5,9)]:
    print("PAIR",j,k,"row differences",np.linalg.norm(D2[j]-D2[k],axis=1))
    print("difference matrix spectrum",np.linalg.svd(D2[j]-D2[k],compute_uv=False))
np.savez("/work/weight_comparisons.npz", A=A,B=B,D1=D1,D2=D2)
