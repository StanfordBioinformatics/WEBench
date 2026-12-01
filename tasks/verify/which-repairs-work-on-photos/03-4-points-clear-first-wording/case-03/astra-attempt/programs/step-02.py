# WHY: Reconstruct and compare weight edits; no network outputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=np.column_stack((W["fc1_w"], W["fc1_b"]))
B=np.column_stack((W["fc2_w"], W["fc2_b"]))
D=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
E=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
P=A+D; Q=B+E
np.savez("/work/heads.npz", A=A,B=B,D=D,E=E,P=P,Q=Q)
print("source fc2 row norms", np.linalg.norm(B[:,:-1],axis=1))
print("source fc2 row means", B[:,:-1].mean(axis=1))
print("source fc2 biases", B[:,-1])
for j in range(10):
    print("\nCAND",j)
    print("edit singular values", np.linalg.svd(D[j],compute_uv=False)[:13], np.linalg.svd(E[j],compute_uv=False))
    print("edit norms weight/bias", np.linalg.norm(D[j,:,:-1]),np.linalg.norm(D[j,:,-1]),np.linalg.norm(E[j,:,:-1]),np.linalg.norm(E[j,:,-1]))
    print("new norms",np.linalg.norm(P[j]),np.linalg.norm(Q[j]))
    print("new fc2 row means",Q[j,:,:-1].mean(axis=1))
    print("new fc2 row norms",np.linalg.norm(Q[j,:,:-1],axis=1))
    print("new fc2 biases",Q[j,:,-1])
print("\nfc1 edit pairwise distances")
print(np.linalg.norm(D[:,None]-D[None,:],axis=(2,3)))
print("\nfc2 edit pairwise distances")
print(np.linalg.norm(E[:,None]-E[None,:],axis=(2,3)))
