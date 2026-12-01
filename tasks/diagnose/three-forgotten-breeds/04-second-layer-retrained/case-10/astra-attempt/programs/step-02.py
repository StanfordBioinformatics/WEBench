# WHY: Compare conv2 channel statistics with class-directed downstream weight products.
import numpy as np
W = np.load("/work/weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=180)
C2 = W["conv2_w"]
A = {i: W[f"conv{i}_w"].sum(axis=(2,3)) for i in (1,2,3,5,6)}
R = np.eye(96)
v = W["conv4_w"].sum(axis=(2,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24] += v[g*24:(g+1)*24]
H = W["fc2_w"] - W["fc2_w"].mean(axis=0)
D = H @ W["fc1_w"] @ A[6] @ A[5] @ R @ A[3]
stats = {
    "bias": W["conv2_b"],
    "mean": C2.mean(axis=(1,2,3)),
    "norm": np.linalg.norm(C2.reshape(64,-1),axis=1),
    "dc_norm": np.linalg.norm(A[2],axis=1),
    "dc_sum": A[2].sum(axis=1),
    "negative_fraction": (C2<0).mean(axis=(1,2,3))
}
print("Channel table: id bias mean norm dc_norm dc_sum neg_fraction")
print(np.column_stack([np.arange(64)] + list(stats.values())))
print("Class path row norms:", np.linalg.norm(D,axis=1))
for k,s in stats.items():
    print(k, "signed path:", np.round(D @ s,3))
    print(k, "path cosine:", np.round((D@s)/(np.linalg.norm(D,axis=1)*np.linalg.norm(s)),3))
print("Head row norms", np.linalg.norm(H,axis=1))
print("Head biases", W["fc2_b"])
np.savez("/work/path_stats.npz", D=D, **stats)
