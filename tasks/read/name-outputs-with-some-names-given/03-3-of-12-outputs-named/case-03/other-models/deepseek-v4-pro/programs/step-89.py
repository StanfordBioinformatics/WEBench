# WHY: Compute PCA on W_eff within each hypothesized group to find an ordering that might correspond to breed order.
import numpy as np

fc2_w = W['fc2_w']
fc1_w = W['fc1_w']
W_eff = fc2_w @ fc1_w

groups = {
    'G1': [8,9,10],
    'G2': [1,3,7],
    'G3': [4,5,11],
    'G4': [0,2,6]
}

for gname, units in groups.items():
    M = W_eff[units]  # (3,128)
    # Center
    mean = np.mean(M, axis=0)
    M_c = M - mean
    U, S, Vt = np.linalg.svd(M_c, full_matrices=False)
    pc1 = Vt[0]  # first principal component
    proj = M_c @ pc1
    print(f"\n{gname} units {units}:")
    for u, p in zip(units, proj):
        print(f"  unit {u}: proj={p:.4f}")
    # Also print the order
    order = np.argsort(proj)
    print(f"  Order by PC1: {[units[i] for i in order]}")
