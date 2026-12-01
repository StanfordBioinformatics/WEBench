# WHY: Compute dog prototype from known dog units and use it to classify groups A and C as dogs vs cats.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']

# Recompute optimal g (from zero init, 1000 steps) - we can reuse from previous if stored, else recompute.
# We'll use the previously computed optimal_g from the last run (stored in variable? Not across blocks.)
# So recompute quickly.

def compute_optimal_g(u, steps=1000, lr=0.05):
    g = np.zeros(128)
    for t in range(steps):
        s = g @ fc1_w.T + fc1_b
        relu_grad = (s > 0).astype(np.float64)
        grad = fc1_w.T @ (fc2_w[u] * relu_grad)
        g += lr * grad
    return g

optimal_g = np.zeros((12, 128))
for u in range(12):
    optimal_g[u] = compute_optimal_g(u)

# Dog units: 7 (breed 6), 8 (breed 11), 11 (breed 9)
dog_units = [7, 8, 11]
g_dog = np.mean(optimal_g[dog_units], axis=0)
g_dog_norm = g_dog / np.linalg.norm(g_dog)

# Project each unit's g onto dog direction
proj_dog = np.array([np.dot(g_dog_norm, optimal_g[u]) for u in range(12)])
print("Projection of optimal g onto dog prototype:")
for u in range(12):
    breed = int(known_units[u]) if known_units[u] >= 0 else '?'
    print(f" Unit {u} (breed {breed}): proj = {proj_dog[u]:.4f}")

# Groups
A = [0,6,9]
C = [2,3,5]
print(f"\nGroup A mean proj: {np.mean(proj_dog[A]):.4f}")
print(f"Group C mean proj: {np.mean(proj_dog[C]):.4f}")

# Also compute cosine similarity between g and g_dog
cos_dog = np.array([np.dot(g_dog_norm, optimal_g[u]) / (np.linalg.norm(optimal_g[u]) + 1e-10) for u in range(12)])
print("\nCosine similarity to dog prototype:")
for u in range(12):
    print(f" Unit {u}: cos = {cos_dog[u]:.4f}")
print(f"Group A mean cos: {np.mean(cos_dog[A]):.4f}")
print(f"Group C mean cos: {np.mean(cos_dog[C]):.4f}")
