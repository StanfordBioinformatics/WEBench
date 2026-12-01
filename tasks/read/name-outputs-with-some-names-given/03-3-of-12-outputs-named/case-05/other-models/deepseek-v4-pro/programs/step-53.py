# WHY: Compute cosine similarity of optimal g for units 2,3 to mean optimal g of group B and group D.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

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

g_norms = np.linalg.norm(optimal_g, axis=1, keepdims=True)
g_normed = optimal_g / np.maximum(g_norms, 1e-10)

group_B = [1,7,8]  # small spitz-like dogs
group_D = [4,10,11]  # other dogs

mean_B = np.mean(optimal_g[group_B], axis=0)
mean_B /= np.linalg.norm(mean_B)
mean_D = np.mean(optimal_g[group_D], axis=0)
mean_D /= np.linalg.norm(mean_D)

for u in [2,3]:
    cos_B = np.dot(g_normed[u], mean_B)
    cos_D = np.dot(g_normed[u], mean_D)
    print(f"Unit {u}: cos with B mean = {cos_B:.4f}, cos with D mean = {cos_D:.4f}")

# Also compute for unit 5
for u in [5]:
    cos_B = np.dot(g_normed[u], mean_B)
    cos_D = np.dot(g_normed[u], mean_D)
    print(f"Unit {u}: cos with B mean = {cos_B:.4f}, cos with D mean = {cos_D:.4f}")
