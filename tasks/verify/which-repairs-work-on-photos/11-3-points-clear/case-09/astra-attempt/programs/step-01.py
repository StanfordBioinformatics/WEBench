# WHY: Inspect supplied weight tensors and candidate update geometry without running any network.
import numpy as np
print(type(W))
A=np.concatenate([W["fc1_w"],W["fc1_b"][:,None]],axis=1)
B=np.concatenate([W["fc2_w"],W["fc2_b"][:,None]],axis=1)
print("source head norms", np.linalg.norm(A),np.linalg.norm(B))
print("source fc2 row norms",np.round(np.linalg.norm(B[:,:-1],axis=1),4))
print("source fc2 biases",np.round(B[:,-1],4))
print("mislabels",np.argmax(W["mislabel_matrix"],axis=1))
updates=[]
for j in range(10):
    D1=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    D2=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    updates.append((D1,D2))
    print(j,"update norms",np.round([np.linalg.norm(D1),np.linalg.norm(D2)],5),
          "repaired norms",np.round([np.linalg.norm(A+D1),np.linalg.norm(B+D2)],5),
          "fc2 biases",np.round((B+D2)[:,-1],3))
np.savez("/work/head_geometry.npz",A=A,B=B,D1=np.array([u[0] for u in updates]),D2=np.array([u[1] for u in updates]))
