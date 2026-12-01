# WHY: Inspect candidate head edits and their deviations from the componentwise median, without running a network.
import numpy as np

print("Weight container:", type(W), "arrays:", len(W))
A1 = np.column_stack((W["fc1_w"], W["fc1_b"]))
A2 = np.column_stack((W["fc2_w"], W["fc2_b"]))
D1 = np.stack([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.stack([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])

features = {
    "fc1_row_mean": D1[:, :, :128].mean(axis=2),
    "fc2_weights": D2[:, :, :128],
    "fc1_bias": D1[:, :, 128],
    "fc2_bias": D2[:, :, 128],
}
print("Source head norms:", np.linalg.norm(A1), np.linalg.norm(A2))
for name, F in features.items():
    axes = tuple(range(1, F.ndim))
    med = np.median(F, axis=0)
    norms = np.sqrt(np.sum(F**2, axis=axes))
    deviations = np.sqrt(np.sum((F-med)**2, axis=axes))
    print("\n", name)
    print("median feature norm:", np.linalg.norm(med))
    print("candidate norms:", np.round(norms, 6))
    print("median deviations:", np.round(deviations, 6))

print("\nFull edit norms:")
print("fc1:", np.round(np.linalg.norm(D1, axis=(1,2)), 6))
print("fc2:", np.round(np.linalg.norm(D2, axis=(1,2)), 6))
np.savez("/work/head_analysis.npz", A1=A1, A2=A2, D1=D1, D2=D2)
