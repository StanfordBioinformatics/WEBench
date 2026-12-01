# WHY: Compare repair tensors algebraically to identify shared mechanisms and conspicuous weight damage.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D=np.stack([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
E=np.stack([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/heads.npz", A=A,B=B,D=D,E=E)
for name,T in [("fc1 edits",D),("fc2 edits",E)]:
    flat=T.reshape(10,-1); norms=np.linalg.norm(flat,axis=1)
    print(name, "cosines:\n",flat@flat.T/np.outer(norms,norms))
    print(name, "pairwise distances:\n",np.linalg.norm(flat[:,None]-flat[None,:],axis=-1))
    print(name,"singular values per edit")
    for j in range(10):
        print(j,np.linalg.svd(T[j],compute_uv=False)[:14])
print("Source output row norms",np.linalg.norm(B,axis=1))
print("Source output biases", B[:,-1])
print("Source output row cosines:\n",B@B.T/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
for j in range(10):
    b=B+E[j]; a=A+D[j]
    print("Candidate",j,
          "\n head norms",np.linalg.norm(a),np.linalg.norm(b),
          "\n output row norms",np.linalg.norm(b,axis=1),
          "\n output bias",b[:,-1],
          "\n output edit row norms",np.linalg.norm(E[j],axis=1))
