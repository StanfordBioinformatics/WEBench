# WHY: Compute optimal g for each unit (from zero) and analyze within-group similarities to assign breeds.
import numpy as np

fc1_w = W['fc1_w']
fc1_b = W['fc1_b']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']
known_units = W['known_units']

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

# Normalize g
g_norm = np.linalg.norm(optimal_g, axis=1, keepdims=True)
g_normed = optimal_g / np.maximum(g_norm, 1e-10)
g_sim = g_normed @ g_normed.T
print("Cosine similarity of optimal g (from zero):")
print(np.round(g_sim, 3))

# Also compute h vectors
h_opt = np.maximum(optimal_g @ fc1_w.T + fc1_b, 0)
h_norm = np.linalg.norm(h_opt, axis=1, keepdims=True)
h_normed = h_opt / np.maximum(h_norm, 1e-10)
h_sim = h_normed @ h_normed.T

# Within group similarities
groups = {
    'A': [0,6,9],
    'B': [7,8,1],
    'C': [2,3,5],
    'D': [11,4,10]
}
breeds_in_group = {
    'A': [0,1,3],  # Abyssinian, Bengal, Maine Coon
    'B': [6,10,11], # Pomeranian, Shiba Inu, Wheaten
    'C': [2,7,8],   # Great Pyrenees, Pug, Samoyed
    'D': [4,5,9]    # Miniature Pinscher, Newfoundland, Scottish Terrier
}
known_unit_to_breed = {7:6, 8:11, 11:9}

print("\nWithin-group g_sim:")
for gname, units in groups.items():
    print(f"Group {gname}: units {units}")
    for i in range(3):
        for j in range(i+1, 3):
            u1, u2 = units[i], units[j]
            print(f"  {u1}-{u2}: {g_sim[u1,u2]:.4f}")
    # also show h_sim
    print("  h_sim:")
    for i in range(3):
        for j in range(i+1, 3):
            u1, u2 = units[i], units[j]
            print(f"  {u1}-{u2}: {h_sim[u1,u2]:.4f}")

# For group B, we know unit 7=breed 6, unit 8=breed 11, unit 1=breed 10.
# We can see if unit 1 is closer to 7 or 8 in g_sim or h_sim.
print("\nGroup B analysis:")
print(f" g_sim(1,7)={g_sim[1,7]:.4f}, g_sim(1,8)={g_sim[1,8]:.4f}")
print(f" h_sim(1,7)={h_sim[1,7]:.4f}, h_sim(1,8)={h_sim[1,8]:.4f}")

# Group D: units 4,10,11. Known unit 11=breed 9.
print("\nGroup D analysis:")
print(f" g_sim(4,11)={g_sim[4,11]:.4f}, g_sim(10,11)={g_sim[10,11]:.4f}, g_sim(4,10)={g_sim[4,10]:.4f}")
print(f" h_sim(4,11)={h_sim[4,11]:.4f}, h_sim(10,11)={h_sim[10,11]:.4f}, h_sim(4,10)={h_sim[4,10]:.4f}")

# Group A: units 0,6,9. All unknown.
print("\nGroup A analysis:")
for i in range(3):
    for j in range(i+1,3):
        u1,u2 = groups['A'][i], groups['A'][j]
        print(f" {u1}-{u2}: g_sim={g_sim[u1,u2]:.4f}, h_sim={h_sim[u1,u2]:.4f}")

# Group C: units 2,3,5.
print("\nGroup C analysis:")
for i in range(3):
    for j in range(i+1,3):
        u1,u2 = groups['C'][i], groups['C'][j]
        print(f" {u1}-{u2}: g_sim={g_sim[u1,u2]:.4f}, h_sim={h_sim[u1,u2]:.4f}")
