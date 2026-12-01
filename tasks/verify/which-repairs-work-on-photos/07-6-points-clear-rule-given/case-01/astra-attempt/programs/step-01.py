# WHY: Reconstruct the candidate weight edits and measure the median deviations specified in the task, without running any network.
import numpy as np
print("W type:", type(W))
print("Array names:", list(W.keys()))
A1 = np.column_stack([W["fc1_w"], W["fc1_b"]])
A2 = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
features = {
    "fc1_rowmean_step": D1[:, :, :128].mean(axis=2),
    "fc2_weight_change": D2[:, :, :128],
    "fc1_bias_change": D1[:, :, 128],
    "fc2_bias_change": D2[:, :, 128],
}
np.set_printoptions(precision=6, suppress=True, linewidth=180)
print("Source norms:", np.linalg.norm(A1), np.linalg.norm(A2))
for name, F in features.items():
    flat = F.reshape(10,-1)
    med = np.median(flat, axis=0)
    norm = np.linalg.norm(flat, axis=1)
    dev = np.linalg.norm(flat - med, axis=1)
    print("\n", name)
    print("Median feature norm:", np.linalg.norm(med))
    print("candidate, feature norm, deviation")
    print(np.column_stack([np.arange(10), norm, dev]))
print("\nFull edit norms (j, d1, d2):")
print(np.column_stack([np.arange(10), np.linalg.norm(D1,axis=(1,2)), np.linalg.norm(D2,axis=(1,2))]))
np.savez("/work/head_diagnostics.npz", A1=A1, A2=A2, D1=D1, D2=D2)
