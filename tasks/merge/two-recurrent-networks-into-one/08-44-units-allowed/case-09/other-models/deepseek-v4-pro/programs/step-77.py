# WHY: Build merged GRU by clustering the 128 units (64 from A + 64 from B) into 44 clusters based on weight-feature similarity, using centroid linkage.
import numpy as np

A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

H = 64

def get_unit_feature(W_ih, W_hh, b_ih, b_hh, V, i):
    # Concatenate all parameters related to this unit across gates and output
    # W_ih rows for r,z,n: each 8-dim => 24
    # W_hh rows for r,z,n: each 64-dim => 192
    # biases: 3 + 3 = 6
    # V column: 4-dim
    feat = np.concatenate([
        W_ih[i, :], W_ih[H+i, :], W_ih[2*H+i, :],
        W_hh[i, :], W_hh[H+i, :], W_hh[2*H+i, :],
        [b_ih[i], b_ih[H+i], b_ih[2*H+i]],
        [b_hh[i], b_hh[H+i], b_hh[2*H+i]],
        V[:, i]
    ])
    return feat

# Build features for all 128 units
features = []
# A units 0..63
for i in range(H):
    features.append(get_unit_feature(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, i))
# B units 64..127
for i in range(H):
    features.append(get_unit_feature(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, i))
features = np.array(features)  # (128, feature_dim)
print("Features shape:", features.shape)

# Normalize features for cosine similarity
norms = np.linalg.norm(features, axis=1, keepdims=True)
feat_norm = features / (norms + 1e-12)

# We also need to keep track of which original units are in which cluster, and their original parameters.
# We'll maintain a list of clusters. Each cluster is a list of original unit indices.
# We'll also maintain the merged parameters for each cluster (the average of its members' parameters).
# Since we need to compute W_hh_new correctly (mean over target units of sum over source units), we need the original W_hh values.
# Let's store original parameters for each unit.

# Original parameters for each unit: for each gate, W_ih row (8), W_hh row (64), b_ih, b_hh; and V column (4).
# We'll store them in a structured array or list of dicts.

unit_params = []
for src_idx, (W_ih, W_hh, b_ih, b_hh, V) in enumerate([(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V), (B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V)]):
    for i in range(H):
        params = {
            'W_ih_r': W_ih[i, :],
            'W_ih_z': W_ih[H+i, :],
            'W_ih_n': W_ih[2*H+i, :],
            'W_hh_r': W_hh[i, :],
            'W_hh_z': W_hh[H+i, :],
            'W_hh_n': W_hh[2*H+i, :],
            'b_ih_r': b_ih[i],
            'b_ih_z': b_ih[H+i],
            'b_ih_n': b_ih[2*H+i],
            'b_hh_r': b_hh[i],
            'b_hh_z': b_hh[H+i],
            'b_hh_n': b_hh[2*H+i],
            'V': V[:, i]
        }
        unit_params.append(params)

# Initialize clusters: each unit is its own cluster
clusters = [[i] for i in range(128)]
# Compute centroid features for each cluster
centroids = features.copy()  # initially each cluster's centroid is its unit's feature

# For W_hh merging, we need to compute the sum over source units for each target unit. 
# We'll maintain the merged W_hh matrix for the current set of clusters.
# But it's easier: we can just perform the clustering based on features, then after we have the final 44 clusters, we compute the merged GRU parameters directly using the formulas.

# So we just need to do the clustering. We'll use a simple greedy algorithm:
# Repeatedly find the pair of clusters with highest cosine similarity between their centroids, and merge them.
# Update centroid as the weighted average of the two centroids.

num_clusters = 128
while num_clusters > 44:
    # Compute similarity between all pairs of clusters
    # Since 128 is small, we can compute the full matrix.
    # Normalize centroids
    cent_norm = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12)
    sim = cent_norm @ cent_norm.T  # (num_clusters, num_clusters)
    # Set diagonal to -1 to avoid self-merge
    np.fill_diagonal(sim, -1)
    # Find the pair with maximum similarity
    i, j = np.unravel_index(np.argmax(sim), sim.shape)
    # Merge cluster j into i
    # Update centroid: weighted average
    size_i = len(clusters[i])
    size_j = len(clusters[j])
    centroids[i] = (centroids[i] * size_i + centroids[j] * size_j) / (size_i + size_j)
    # Merge member lists
    clusters[i].extend(clusters[j])
    # Remove cluster j
    clusters.pop(j)
    centroids = np.delete(centroids, j, axis=0)
    num_clusters -= 1
    if num_clusters % 10 == 0:
        print(f"Merged down to {num_clusters} clusters")

print("Final number of clusters:", len(clusters))
for idx, c in enumerate(clusters):
    print(f"Cluster {idx}: size {len(c)}, members {c}")

# Now build the merged GRU with 44 units.
# For each cluster k, let its members be original unit indices (0..127).
# The new unit's parameters:
# W_ih_r[k] = avg_{i in C_k} W_ih_r[i]
# W_hh_r[k, m] = avg_{i in C_k} sum_{j in C_m} W_hh_r[i, j]
# etc.

H_new = 44
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)
c_new[:4] = A_c
c_new[4:] = B_c

# Precompute for each original unit its source network (0 for A, 1 for B) and its index within that network
unit_src = [0 if idx < 64 else 1 for idx in range(128)]
unit_local_idx = [idx if idx < 64 else idx - 64 for idx in range(128)]

# For each cluster, we'll compute the averages
for k, members in enumerate(clusters):
    size = len(members)
    # Average input weights and biases
    for gate, g_idx in [('r', 0), ('z', 1), ('n', 2)]:
        w_ih_sum = np.zeros(8)
        b_ih_sum = 0.0
        b_hh_sum = 0.0
        for idx in members:
            p = unit_params[idx]
            w_ih_sum += p[f'W_ih_{gate}']
            b_ih_sum += p[f'b_ih_{gate}']
            b_hh_sum += p[f'b_hh_{gate}']
        W_ih_new[g_idx*H_new + k, :] = w_ih_sum / size
        b_ih_new[g_idx*H_new + k] = b_ih_sum / size
        b_hh_new[g_idx*H_new + k] = b_hh_sum / size
    
    # Output weights: sum over members, but careful: A outputs only from A units, B outputs from B units.
    # Original V is (4,64) for A and (4,64) for B. In the merged GRU, V is (8,44).
    # The first 4 outputs are for A, last 4 for B.
    # For an original unit from A, its V column contributes to outputs 0-3.
    # For B, contributes to 4-7.
    # The new unit's V column should be the sum of V columns of its members (since we approximate h_i by z_k).
    V_A_sum = np.zeros(4)
    V_B_sum = np.zeros(4)
    for idx in members:
        if unit_src[idx] == 0:  # A
            V_A_sum += unit_params[idx]['V']
        else:  # B
            V_B_sum += unit_params[idx]['V']
    V_new[:4, k] = V_A_sum
    V_new[4:, k] = V_B_sum

# Recurrent weights: W_hh_new[gate][k, m] = (1/|C_k|) * sum_{i in C_k} sum_{j in C_m} W_hh_gate[i, j]
for gate, g_idx in [('r', 0), ('z', 1), ('n', 2)]:
    for k, members_k in enumerate(clusters):
        for m, members_m in enumerate(clusters):
            total = 0.0
            for i in members_k:
                # original W_hh row for unit i (target)
                # W_hh row length is 128? No, original W_hh is 64x64 for each source separately.
                # For unit i, its W_hh row is a 64-dim vector (connections from all units in its own source).
                # The source of unit i determines which W_hh to use.
                # If unit i is from A, its W_hh row only has connections from A units (indices 0..63).
                # If from B, from B units (64..127 in our indexing, but original B W_hh is 64x64 with local indices).
                # So for a given i (original index in 0..127), we need to get its connection to original unit j.
                # j is also in 0..127. If i and j are from different sources, there is NO original connection (weight = 0).
                src_i = unit_src[i]
                local_i = unit_local_idx[i]
                for j in members_m:
                    src_j = unit_src[j]
                    local_j = unit_local_idx[j]
                    if src_i == src_j:
                        # Use the appropriate source weight matrix
                        if src_i == 0:
                            total += A_W_hh[g_idx*H + local_i, local_j]
                        else:
                            total += B_W_hh[g_idx*H + local_i, local_j]
                    # else: no connection, add 0
            W_hh_new[g_idx*H_new + k, m] = total / len(members_k)

# Check for NaNs
print("Any NaN:", np.any(np.isnan(W_ih_new)) or np.any(np.isnan(W_hh_new)) or np.any(np.isnan(b_ih_new)) or np.any(np.isnan(b_hh_new)) or np.any(np.isnan(V_new)))

# Save
np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("Clustered merged GRU saved.")
