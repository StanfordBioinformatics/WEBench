# WHY: Compute per-unit state means and stds from pass 1 to prepare for bias compensation.
import numpy as np
data = np.load('/work/pass_1.npz')
A_state = data['A__state'].reshape(-1, 64)
B_state = data['B__state'].reshape(-1, 64)
A_mean = A_state.mean(axis=0)
A_std = A_state.std(axis=0)
B_mean = B_state.mean(axis=0)
B_std = B_state.std(axis=0)
print("A state std sorted (lowest 10):", np.sort(A_std)[:10])
print("B state std sorted (lowest 10):", np.sort(B_std)[:10])
print("A mean range:", A_mean.min(), A_mean.max())
print("B mean range:", B_mean.min(), B_mean.max())

# Also get gate means
A_r = data['A__reset_gate'].mean(axis=(0,1))
A_z = data['A__update_gate'].mean(axis=(0,1))
B_r = data['B__reset_gate'].mean(axis=(0,1))
B_z = data['B__update_gate'].mean(axis=(0,1))

# Output contributions
A_V = W['A_V']
B_V = W['B_V']
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std
A_order = np.argsort(A_out_contrib)[::-1]
B_order = np.argsort(B_out_contrib)[::-1]

# Print top 22 and bottom 10
print("A top 22:", A_order[:22])
print("A bottom 10:", A_order[-10:])
print("B top 22:", B_order[:22])
print("B bottom 10:", B_order[-10:])
