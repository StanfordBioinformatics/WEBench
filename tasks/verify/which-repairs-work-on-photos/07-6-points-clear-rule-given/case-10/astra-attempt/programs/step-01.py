# WHY: Measure candidate weight edits only; no network outputs or activations are computed.
import numpy as np

A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
R1 = A1[None] + D1
R2 = A2[None] + D2
np.savez("/work/weight_analysis.npz", A1=A1, A2=A2, D1=D1, D2=D2, R1=R1, R2=R2)

print("Source norm, mean, std")
for name in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    a = W[name]
    print(name, np.linalg.norm(a), a.mean(), a.std())

features = {
    "fc1_mean": D1[:,:,:128].mean(axis=2),
    "fc1_bias": D1[:,:,128],
    "fc2_weight": D2[:,:,:128],
    "fc2_bias": D2[:,:,128],
}
print("\nCandidate edit norms")
print(" j   fc1_mean  fc1_centered  fc1_bias   fc2_weight  fc2_bias")
for j in range(10):
    dw = D1[j,:,:128]
    print(j, *[f"{x:.6f}" for x in [
        np.linalg.norm(dw.mean(axis=1)),
        np.linalg.norm(dw-dw.mean(axis=1,keepdims=True)),
        np.linalg.norm(D1[j,:,128]),
        np.linalg.norm(D2[j,:,:128]),
        np.linalg.norm(D2[j,:,128])]])

print("\nFeature distances to coordinatewise candidate median")
for name, a in features.items():
    med = np.median(a,axis=0)
    dist = np.linalg.norm((a-med).reshape(10,-1),axis=1)
    print(name, "median norm",np.linalg.norm(med))
    print(np.round(dist,6))
print("\nSource fc2 row means",np.round(A2[:,:128].mean(axis=1),5))
print("Source fc2 biases",np.round(A2[:,128],5))
print("Candidate fc2 row means\n",np.round(R2[:,:,:128].mean(axis=2),5))
print("Candidate fc2 biases\n",np.round(R2[:,:,128],5))
