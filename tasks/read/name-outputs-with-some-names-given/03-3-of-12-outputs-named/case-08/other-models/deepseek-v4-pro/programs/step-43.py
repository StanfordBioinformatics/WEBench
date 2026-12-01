# WHY: Use known differences to define "white patch" direction and classify group D units.
import numpy as np

fc2_w = W['fc2_w']
v0 = fc2_w[0]  # Birman (white paws)
v3 = fc2_w[3]  # Ragdoll (white paws, white chin)
v4 = fc2_w[4]  # Siamese (no white)
v5 = fc2_w[5]  # GSP (white chest)

# Define white patch direction as Birman - Siamese
d_white = v0 - v4
d_white_norm = np.linalg.norm(d_white)

# Also direction from GSP? Not yet.

# Project all units onto d_white
for u in range(12):
    proj = np.dot(fc2_w[u], d_white) / d_white_norm
    print(f"Unit {u}: projection on d_white = {proj:.4f}")

# Also compute direction for "white chin" maybe v3 - v0
d_chin = v3 - v0
d_chin_norm = np.linalg.norm(d_chin)
print("\nProjection on d_chin:")
for u in range(12):
    proj = np.dot(fc2_w[u], d_chin) / d_chin_norm
    print(f"Unit {u}: {proj:.4f}")

# For group D, we want to distinguish Leonberger (no white chest) from Staffie (white chest).
# GSP has white chest. So units with white chest should have higher projection on d_white.
# Also compute projection on v5 - v6 and v5 - v8
v6 = fc2_w[6]
v8 = fc2_w[8]
d_gsp_minus_6 = v5 - v6
d_gsp_minus_8 = v5 - v8
print("\nProjection on d_gsp_minus_6 (GSP - unit6):")
for u in range(12):
    proj = np.dot(fc2_w[u], d_gsp_minus_6) / np.linalg.norm(d_gsp_minus_6)
    print(f"Unit {u}: {proj:.4f}")
print("\nProjection on d_gsp_minus_8 (GSP - unit8):")
for u in range(12):
    proj = np.dot(fc2_w[u], d_gsp_minus_8) / np.linalg.norm(d_gsp_minus_8)
    print(f"Unit {u}: {proj:.4f}")
