# WHY: Analyze similarity in W_eff space (fc2_w @ fc1_w) which might capture the feature transformation better.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # (12, 128)
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
sim_eff = W_eff_norm @ W_eff_norm.T

print("Similarity matrix (W_eff):")
print(np.array_str(sim_eff, precision=3, suppress_small=True))

print("\nTop-3 most similar units for each unit (W_eff):")
for i in range(12):
    s = sim_eff[i].copy()
    s[i] = -2
    top3 = np.argsort(-s)[:3]
    print(f"unit {i}: top3={top3}, sims={[sim_eff[i,j] for j in top3]}")
