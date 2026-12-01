# WHY: Summarize output-head parameters to identify labels suppressed by fine-tuning.
import numpy as np
print("Tensors:", list(W.keys()))
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("unit   bias       mean_w      std_w       norm_w     positive_fraction")
for j in range(12):
    print(f"{j:2d}  {b[j]: .6f}  {V[j].mean(): .6f}  {V[j].std(): .6f}  {np.linalg.norm(V[j]): .6f}  {(V[j]>0).mean(): .4f}")
print("fc1 bias summary:", np.min(W["fc1_b"]), np.mean(W["fc1_b"]), np.max(W["fc1_b"]))
print("fc2 row cosine similarities:")
N = V / np.linalg.norm(V, axis=1, keepdims=True)
print(np.round(N @ N.T, 3))
