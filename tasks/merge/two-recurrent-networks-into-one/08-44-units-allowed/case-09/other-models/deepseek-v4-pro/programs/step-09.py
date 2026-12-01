# WHY: Load the pass results and analyze the state trajectories to estimate required dimensionality.
import numpy as np
data = np.load('/work/pass_1.npz')
A_out = data['A__outputs']  # (4,256,4)
A_state = data['A__state']  # (4,256,64)
B_out = data['B__outputs']
B_state = data['B__state']

print("A_out shape:", A_out.shape)
print("A_state shape:", A_state.shape)

# Concatenate all time steps and sequences for PCA
A_state_flat = A_state.reshape(-1, 64)  # (1024, 64)
B_state_flat = B_state.reshape(-1, 64)

# Center
A_state_centered = A_state_flat - A_state_flat.mean(axis=0, keepdims=True)
B_state_centered = B_state_flat - B_state_flat.mean(axis=0, keepdims=True)

# SVD
Ua, sa, Vta = np.linalg.svd(A_state_centered, full_matrices=False)
Ub, sb, Vtb = np.linalg.svd(B_state_centered, full_matrices=False)

print("A state singular values (top 20):")
print(sa[:20])
print("B state singular values (top 20):")
print(sb[:20])

# Cumulative explained variance
def explained_var(s):
    var = s**2
    total = np.sum(var)
    cum = np.cumsum(var) / total
    return cum

cum_a = explained_var(sa)
cum_b = explained_var(sb)
for thresh in [0.9, 0.95, 0.99, 0.999]:
    d_a = np.searchsorted(cum_a, thresh) + 1
    d_b = np.searchsorted(cum_b, thresh) + 1
    print(f"Dim for {thresh}: A {d_a}, B {d_b}, sum {d_a+d_b}")
