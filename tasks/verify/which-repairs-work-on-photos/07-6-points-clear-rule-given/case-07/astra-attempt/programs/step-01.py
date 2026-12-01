# WHY: Inspect head weights and candidate edits, especially row means and bias changes.
import numpy as np
print("W type:", type(W).__name__)
print("Keys:", list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_edits.npz", A1=A1, A2=A2, D1=D1, D2=D2)
print("Source norms:", np.linalg.norm(A1[:,:128]), np.linalg.norm(A1[:,128]),
      np.linalg.norm(A2[:,:128]), np.linalg.norm(A2[:,128]))
print("j | fc1 weight norm | row-constant norm | centered norm | bias norm | fc2 weight norm | bias norm")
for j in range(10):
    d = D1[j,:,:128]
    m = d.mean(axis=1, keepdims=True)
    print(j, *[round(float(x),6) for x in (
        np.linalg.norm(d), np.sqrt(128)*np.linalg.norm(m),
        np.linalg.norm(d-m), np.linalg.norm(D1[j,:,128]),
        np.linalg.norm(D2[j,:,:128]), np.linalg.norm(D2[j,:,128]))])
