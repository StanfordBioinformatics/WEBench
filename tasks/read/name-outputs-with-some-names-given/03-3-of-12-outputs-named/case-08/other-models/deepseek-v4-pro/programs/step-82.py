# WHY: Classify clusters B and C as cat or dog groups by comparing unit similarities to known cat and dog centroids.
import numpy as np

fc2_w = W['fc2_w']; fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # 12x128
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms==0] = 1
W_eff_n = W_eff / norms

# Known cat units (0,3,4) and dog units (5,6,8) -- all three in cluster D are dogs
cat_centroid = np.mean(W_eff_n[[0,3,4]], axis=0)
dog_centroid = np.mean(W_eff_n[[5,6,8]], axis=0)
cat_centroid /= np.linalg.norm(cat_centroid)
dog_centroid /= np.linalg.norm(dog_centroid)

print("Unit\tCatSim\tDogSim\tDiff (Cat-Dog)")
for u in range(12):
    sim_cat = np.dot(W_eff_n[u], cat_centroid)
    sim_dog = np.dot(W_eff_n[u], dog_centroid)
    diff = sim_cat - sim_dog
    print(f"{u}\t{sim_cat:.4f}\t{sim_dog:.4f}\t{diff:.4f}")

# Based on this, assign group B and C:
# If a unit has positive diff, it's cat-like; negative diff, dog-like.
print("\nCluster B (1,2,7):")
for u in [1,2,7]:
    diff = np.dot(W_eff_n[u], cat_centroid) - np.dot(W_eff_n[u], dog_centroid)
    print(f"Unit {u}: diff={diff:.4f}")
print("Cluster C (9,10,11):")
for u in [9,10,11]:
    diff = np.dot(W_eff_n[u], cat_centroid) - np.dot(W_eff_n[u], dog_centroid)
    print(f"Unit {u}: diff={diff:.4f}")
