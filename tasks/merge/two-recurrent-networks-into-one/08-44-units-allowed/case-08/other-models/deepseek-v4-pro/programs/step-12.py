# WHY: Compute importance of each hidden unit for A and B to decide which to keep
import numpy as np

data_pass = np.load('/work/pass_1.npz')
A_state = data_pass['A__state']  # (8, 256, 64)
B_state = data_pass['B__state']

# Load source weights
src = np.load('/work/_public.npz')
A_V = src['A_V']  # (4,64)
A_c = src['A_c']
B_V = src['B_V']
B_c = src['B_c']

# Compute mean and variance of each unit
A_mean = np.mean(A_state, axis=(0,1))
A_var = np.var(A_state, axis=(0,1))
B_mean = np.mean(B_state, axis=(0,1))
B_var = np.var(B_state, axis=(0,1))

# Output weight column norms
A_V_norm = np.linalg.norm(A_V, axis=0)  # (64,)
B_V_norm = np.linalg.norm(B_V, axis=0)

# Score: variance * V_norm^2 (contribution to output variance after mean compensation)
A_score = A_var * (A_V_norm**2)
B_score = B_var * (B_V_norm**2)

# Sort units by score descending
A_order = np.argsort(-A_score)
B_order = np.argsort(-B_score)

print("Top 25 A units scores:")
for i in range(25):
    idx = A_order[i]
    print(f"  unit {idx}: score={A_score[idx]:.6f}, var={A_var[idx]:.6f}, V_norm={A_V_norm[idx]:.4f}, mean_abs={np.mean(np.abs(A_state[:,:,idx])):.6f}")

print("\nTop 25 B units scores:")
for i in range(25):
    idx = B_order[i]
    print(f"  unit {idx}: score={B_score[idx]:.6f}, var={B_var[idx]:.6f}, V_norm={B_V_norm[idx]:.4f}, mean_abs={np.mean(np.abs(B_state[:,:,idx])):.6f}")

# Also compute total output variance
A_out = data_pass['A__outputs']
B_out = data_pass['B__outputs']
A_out_var = np.var(A_out.reshape(-1, 4), axis=0)
B_out_var = np.var(B_out.reshape(-1, 4), axis=0)
print("\nA output variance per channel:", A_out_var)
print("B output variance per channel:", B_out_var)

# What is the sum of scores vs total output variance?
print("Sum of A scores:", np.sum(A_score))
print("Sum of A output variance:", np.sum(A_out_var))
print("Ratio:", np.sum(A_score) / np.sum(A_out_var))
