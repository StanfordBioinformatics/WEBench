# WHY: Compute state means and standard deviations from the loaded pass data.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']
A_V = W['A_V']
B_V = W['B_V']

A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)
A_mean = A_state_flat.mean(axis=0)
A_std = A_state_flat.std(axis=0)
B_mean = B_state_flat.mean(axis=0)
B_std = B_state_flat.std(axis=0)

# Output contribution: norm of V column * state std
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std

# Sort units by contribution
A_order = np.argsort(A_out_contrib)[::-1]
B_order = np.argsort(B_out_contrib)[::-1]
print("A top 22 units:", A_order[:22])
print("B top 22 units:", B_order[:22])

# Also compute the total output contribution preserved by top k
total_A = A_out_contrib.sum()
total_B = B_out_contrib.sum()
for k in [10, 15, 20, 22]:
    print(f"A top {k} preserves {A_out_contrib[A_order[:k]].sum()/total_A:.4f}")
    print(f"B top {k} preserves {B_out_contrib[B_order[:k]].sum()/total_B:.4f}")
