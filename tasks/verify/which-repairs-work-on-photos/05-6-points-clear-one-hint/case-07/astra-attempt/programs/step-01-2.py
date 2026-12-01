# WHY: Inspect head weights and candidate edits, including their row-constant and row-centered components.
import numpy as np
print(type(W))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
for name,A in [("fc1",A1),("fc2",A2)]:
    M = A[:,:-1]
    print(name, "weight norm", np.linalg.norm(M), "bias norm", np.linalg.norm(A[:,-1]))
    print("row means", np.round(M.mean(1),5))
for j in range(10):
    D1 = W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T
    D2 = W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T
    vals=[]
    for A,D in [(A1,D1),(A2,D2)]:
        m=D[:,:-1].mean(1)
        R=A+D
        vals.append(dict(update_norm=float(np.linalg.norm(D)),
                         constant_norm=float(np.sqrt(128)*np.linalg.norm(m)),
                         centered_norm=float(np.linalg.norm(D[:,:-1]-m[:,None])),
                         bias_norm=float(np.linalg.norm(D[:,-1])),
                         repaired_mean_norm=float(np.sqrt(128)*np.linalg.norm(R[:,:-1].mean(1))),
                         repaired_centered_norm=float(np.linalg.norm(R[:,:-1]-R[:,:-1].mean(1)[:,None]))))
    print("cand",j,vals)
