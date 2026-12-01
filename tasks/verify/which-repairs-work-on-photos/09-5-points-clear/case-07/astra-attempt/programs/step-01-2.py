# WHY: Inspect supplied head weights and candidate edits using only weight algebra.
import numpy as np
print("W type:", type(W))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
print("Head norms:", np.linalg.norm(A1), np.linalg.norm(A2))
D1=[]; D2=[]
for j in range(10):
    d1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    d2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    D1.append(d1); D2.append(d2)
    print(j, "edit norms", np.round([np.linalg.norm(d1),np.linalg.norm(d2)],4),
          "repaired norms", np.round([np.linalg.norm(A1+d1),np.linalg.norm(A2+d2)],4))
    print("  edit singular values:", np.round(np.linalg.svd(d1,compute_uv=False)[:12],3),
          np.round(np.linalg.svd(d2,compute_uv=False),3))
np.savez("/work/head_analysis.npz",A1=A1,A2=A2,D1=np.array(D1),D2=np.array(D2))
for name,D in [("D1",D1),("D2",D2)]:
    F=np.array(D).reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"cosines:\n",np.round((F@F.T)/(norms[:,None]*norms[None,:]),3))
print("Mislabel matrix:\n",W["mislabel_matrix"])
