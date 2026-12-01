# WHY: Compute metrics to assign specific breeds within groups.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']

# Recompute optimal g with a consistent method (from zero, 1000 steps, lr=0.05)
def compute_optimal_g(u):
    g = np.zeros(128)
    for t in range(1000):
        s = g @ fc1_w.T + fc1_b
        relu_grad = (s > 0).astype(np.float64)
        grad = fc1_w.T @ (fc2_w[u] * relu_grad)
        g += 0.05 * grad
    return g

optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)

# Norms
g_norms = np.linalg.norm(optimal_g, axis=1)
print("Optimal g norms:")
for u in range(12):
    breed = int(known_units[u]) if known_units[u] >= 0 else '?'
    print(f" Unit {u}: norm = {g_norms[u]:.4f} (breed {breed})")

# Cosine similarity matrix (already computed before, but recompute)
g_normed = optimal_g / np.maximum(g_norms, 1e-10)[:, None]
g_sim = g_normed @ g_normed.T

# For group A (0,6,9) -> breeds 0,1,3. Which is 3 (Maine Coon)? The one least similar to the others.
# Pairwise similarities in A:
print("\nGroup A similarities:")
for i in range(3):
    for j in range(i+1,3):
        u1, u2 = [0,6,9][i], [0,6,9][j]
        print(f" {u1}-{u2}: g_sim = {g_sim[u1,u2]:.4f}")

# The pair with highest sim is likely 0 and 1; the outlier is 3. So 9 is 3.
# Now 0 vs 6 for breeds 0 vs 1. Compute their similarity to known dog units (maybe one is more dog-like? No).
# Compute their similarity to the mean of all dog units (B,C,D).
dog_units = [1,7,8, 2,3,5, 4,10,11]  # all dogs according to our grouping
cat_units = [0,6,9]
dog_mean_g = np.mean(optimal_g[dog_units], axis=0)
dog_mean_g /= np.linalg.norm(dog_mean_g)
cat_mean_g = np.mean(optimal_g[cat_units], axis=0)
cat_mean_g /= np.linalg.norm(cat_mean_g)

# Project each cat onto dog_mean and cat_mean
for u in cat_units:
    proj_dog = np.dot(optimal_g[u], dog_mean_g) / (g_norms[u] + 1e-10)
    proj_cat = np.dot(optimal_g[u], cat_mean_g) / (g_norms[u] + 1e-10)
    print(f" Unit {u}: proj onto dog_mean = {proj_dog:.4f}, onto cat_mean = {proj_cat:.4f}")

# For group C (2,3,5) -> breeds 2,7,8. 5 is Pug (7). So 2 and 3 are 2 and 8.
# Compute similarity of 2 and 3 to the mean of small dogs (group B) and large dogs (group C itself?).
# Maybe breed 8 (Samoyed) is more similar to small dogs than breed 2 (Great Pyrenees)? Let's check.
small_dog_units = [1,7,8]  # B
large_dog_units = [2,3,5]  # C, but 5 is Pug which is small. Actually C has two large, one small.
# So maybe compare to group B (all small) and to group D (mixed).
print("\nGroup C similarities:")
for u in [2,3]:
    sim_to_B = np.mean([g_sim[u,v] for v in small_dog_units])
    sim_to_D = np.mean([g_sim[u,v] for v in [4,10,11]])
    print(f" Unit {u}: mean g_sim to B (small dogs) = {sim_to_B:.4f}, to D = {sim_to_D:.4f}")

# Also compute similarity to unit 5 (Pug)
print(f" g_sim(2,5) = {g_sim[2,5]:.4f}, g_sim(3,5) = {g_sim[3,5]:.4f}")

# For group D (4,10,11) -> 11 is 9 (Scottish), 4 and 10 are 4 and 5.
print("\nGroup D similarities:")
print(f" g_sim(4,11) = {g_sim[4,11]:.4f}, g_sim(10,11) = {g_sim[10,11]:.4f}, g_sim(4,10) = {g_sim[4,10]:.4f}")
# Already clear: 4 is close to 11, 10 is far.
