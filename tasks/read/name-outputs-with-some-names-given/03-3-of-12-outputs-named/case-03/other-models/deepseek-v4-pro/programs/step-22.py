# WHY: Use the known units as anchors to find the closest unknown units in W_eff space, and try to identify group members.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w  # (12, 128)
W_eff_norm = W_eff / np.linalg.norm(W_eff, axis=1, keepdims=True)

# Cosine distance matrix
dist = 1 - W_eff_norm @ W_eff_norm.T

known_units_list = [2, 4, 5]  # Pom, Saint Bernard, Pit Bull
unknown_units = [i for i in range(12) if i not in known_units_list]

print("Closest unknown units to unit 2 (Pom, group 4):")
idx = np.argsort(dist[2])
for i in idx:
    if i in unknown_units:
        print(f"  unit {i}: dist={dist[2,i]:.4f}")

print("\nClosest unknown units to unit 4 (Saint Bernard, group 3):")
idx = np.argsort(dist[4])
for i in idx:
    if i in unknown_units:
        print(f"  unit {i}: dist={dist[4,i]:.4f}")

print("\nClosest unknown units to unit 5 (Pit Bull, group 3):")
idx = np.argsort(dist[5])
for i in idx:
    if i in unknown_units:
        print(f"  unit {i}: dist={dist[5,i]:.4f}")

# Also compute the distance between the two known units in group 3:
print(f"\nDistance between unit 4 and unit 5: {dist[4,5]:.4f}")

# For group 3, we expect a third unit that is close to both 4 and 5.
# Compute sum of distances to 4 and 5 for each unknown:
print("\nSum of distances to units 4 and 5 for unknown units:")
for i in unknown_units:
    sum_dist = dist[i,4] + dist[i,5]
    print(f"  unit {i}: sum={sum_dist:.4f} (d4={dist[i,4]:.4f}, d5={dist[i,5]:.4f})")

# For group 4, we expect two units close to unit 2.
print("\nSum of distances to unit 2 for unknown units (to find group 4 members):")
for i in unknown_units:
    print(f"  unit {i}: dist={dist[2,i]:.4f}")
