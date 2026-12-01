# WHY: Analyze weights to check if B is a permuted and rescaled version of A.
import numpy as np

A_W1 = W['A_W1']
A_b1 = W['A_b1']
A_W2 = W['A_W2']
A_b2 = W['A_b2']
A_W3 = W['A_W3']
A_b3 = W['A_b3']
A_W4 = W['A_W4']
A_b4 = W['A_b4']

B_W1 = W['B_W1']
B_b1 = W['B_b1']
B_W2 = W['B_W2']
B_b2 = W['B_b2']
B_W3 = W['B_W3']
B_b3 = W['B_b3']
B_W4 = W['B_W4']
B_b4 = W['B_b4']

# Check if there is a permutation of rows in W1 that aligns with scaling.
# For each A neuron, find best matching B neuron by cosine similarity.
# But we need exact scaling: B_W1[j] = s * A_W1[i] for some s>0.
# Let's compute for each pair (i,j) the ratio for non-zero entries.
# Since weights are small, we can try to find s by median ratio.

def find_scaling(v1, v2, tol=1e-6):
    # v1, v2 are 1D arrays. Return s such that v2 = s * v1, or None.
    # Check where v1 != 0.
    mask = (np.abs(v1) > 1e-12)
    if not np.any(mask):
        # v1 is zero vector. Then v2 must also be zero.
        if np.all(np.abs(v2) < 1e-12):
            return 1.0  # any scaling? Actually 0 = s*0 for any s. We'll handle separately.
        else:
            return None
    ratios = v2[mask] / v1[mask]
    if np.max(np.abs(ratios - ratios[0])) < tol:
        s = ratios[0]
        # Also check that where v1 is zero, v2 must be zero.
        if np.any(np.abs(v2[~mask]) > 1e-12):
            return None
        return s
    else:
        return None

# Try to match layer 1
matches1 = []
used_B = set()
for i in range(256):
    best_j = -1
    best_s = None
    for j in range(256):
        if j in used_B:
            continue
        s = find_scaling(A_W1[i], B_W1[j])
        if s is not None and s > 0:
            # Also check bias
            s_b = find_scaling(np.array([A_b1[i]]), np.array([B_b1[j]]))
            if s_b is not None and abs(s_b - s) < 1e-6:
                best_j = j
                best_s = s
                break
    if best_j >= 0:
        matches1.append((i, best_j, best_s))
        used_B.add(best_j)
    else:
        matches1.append((i, -1, None))

print("Layer 1 matches found:", sum(1 for m in matches1 if m[1] >= 0))
# If all 256 match, then we have a permutation and scaling.
