# WHY: Inspect candidate weight edits only; no network is run.
import numpy as np
print("W keys:", list(W.keys()))
base1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
base2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
d1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
d2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
np.savez("/work/head_edits.npz", base1=base1, base2=base2, d1=d1, d2=d2)
print("Source norms W1, b1, W2, b2:", *(np.linalg.norm(a) for a in
      (base1[:,:-1], base1[:,-1], base2[:,:-1], base2[:,-1])))
print("j | D1 norm | row-mean component norm | centered D1 norm | db1 norm | D2w norm | db2 norm")
for j in range(10):
    dm=d1[j,:,:-1].mean(axis=1,keepdims=True)
    print(j, *[round(float(x),6) for x in (
        np.linalg.norm(d1[j,:,:-1]),
        np.linalg.norm(dm)*np.sqrt(128),
        np.linalg.norm(d1[j,:,:-1]-dm),
        np.linalg.norm(d1[j,:,-1]),
        np.linalg.norm(d2[j,:,:-1]),
        np.linalg.norm(d2[j,:,-1]))])
