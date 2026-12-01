# WHY: Compute cat-dog direction from known units to classify clusters as cat or dog groups.
import numpy as np

fc2_w = W['fc2_w']
v_cat = (fc2_w[0] + fc2_w[3]) / 2.0
v_dog = fc2_w[5]
dir_cat_dog = v_cat - v_dog
dir_norm = np.linalg.norm(dir_cat_dog)

print("Projection onto cat-dog direction (positive = cat-like):")
for u in range(12):
    proj = np.dot(fc2_w[u], dir_cat_dog) / dir_norm
    print(f"Unit {u}: {proj:.4f}")

# Now compute mean projection for each cluster
clusters = {
    'A': [0,3,4],
    'B': [1,2,7],
    'C': [9,10,11],
    'D': [5,6,8]
}
for name, units in clusters.items():
    mean_proj = np.mean([np.dot(fc2_w[u], dir_cat_dog) / dir_norm for u in units])
    print(f"Cluster {name}: mean projection = {mean_proj:.4f}")
