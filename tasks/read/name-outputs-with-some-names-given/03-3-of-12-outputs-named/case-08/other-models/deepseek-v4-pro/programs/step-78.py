# WHY: Compute cosine similarity of each unit's effective weight vector to cat and dog centroids.
import numpy as np

fc2_w = W['fc2_w']; fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # 12x128
norms = np.linalg.norm(W_eff, axis=1, keepdims=True)
norms[norms==0] = 1
W_eff_n = W_eff / norms

cat_units = [0,3,4]  # known cats (Birman, Ragdoll, Siamese)
dog_units = [5,6,8]  # known dogs (GSP, Leon?, Staffie?)
cat_center = np.mean(W_eff_n[cat_units], axis=0)
dog_center = np.mean(W_eff_n[dog_units], axis=0)
cat_center /= np.linalg.norm(cat_center)
dog_center /= np.linalg.norm(dog_center)

print("Unit\tCatSim\tDogSim\tDiff(Cat-Dog)")
for u in range(12):
    sim_cat = np.dot(W_eff_n[u], cat_center)
    sim_dog = np.dot(W_eff_n[u], dog_center)
    print(f"{u}\t{sim_cat:.4f}\t{sim_dog:.4f}\t{sim_cat-sim_dog:.4f}")
