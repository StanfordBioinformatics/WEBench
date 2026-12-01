# WHY: Cluster the 12 units into 4 groups of 3 based on weight similarity, using known units as anchors.
import numpy as np

fc2_w = W['fc2_w']  # (12, 128)
# Normalize rows
fc2_w_norm = fc2_w / np.linalg.norm(fc2_w, axis=1, keepdims=True)
# Cosine similarity matrix
sim = fc2_w_norm @ fc2_w_norm.T

# Also compute similarity in W_eff space
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)
sim_eff = W_eff_norm @ W_eff_norm.T

print("Known units: 2 (Pom, group 4), 4 (Saint Bernard, group 3), 5 (Pit Bull, group 3)")
print("\nSimilarity of unit 2 with others (fc2_w):")
for i in range(12):
    print(f"  unit {i}: {sim[2,i]:.4f}")
print("\nSimilarity of unit 4 with others:")
for i in range(12):
    print(f"  unit {i}: {sim[4,i]:.4f}")
print("\nSimilarity of unit 5 with others:")
for i in range(12):
    print(f"  unit {i}: {sim[5,i]:.4f}")

# Try to find groups by looking for the two most similar units to each known unit, excluding the known itself.
# For unit 2 (group 4): top similarities
print("\nTop similarities for unit 2:")
idx = np.argsort(-sim[2])
for i in idx[:5]:
    print(f"  unit {i}: {sim[2,i]:.4f}")

# For unit 4 (group 3):
print("\nTop similarities for unit 4:")
idx = np.argsort(-sim[4])
for i in idx[:5]:
    print(f"  unit {i}: {sim[4,i]:.4f}")

# For unit 5 (group 3):
print("\nTop similarities for unit 5:")
idx = np.argsort(-sim[5])
for i in idx[:5]:
    print(f"  unit {i}: {sim[5,i]:.4f}")

# Let's also look at the similarity matrix as a heatmap
print("\nFull similarity matrix (fc2_w):")
print(np.array_str(sim, precision=2, suppress_small=True))
