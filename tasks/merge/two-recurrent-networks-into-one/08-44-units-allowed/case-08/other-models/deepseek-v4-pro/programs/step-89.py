# WHY: Identify active units (variance > threshold) for A and B to see how many are actually needed.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)

A_var = np.var(A_state.reshape(-1, 64), axis=0)
B_var = np.var(B_state.reshape(-1, 64), axis=0)

print("A units with var > 1e-6:", np.sum(A_var > 1e-6))
print("A units with var > 1e-4:", np.sum(A_var > 1e-4))
print("A units with var > 1e-3:", np.sum(A_var > 1e-3))
print("A top 30 var:", np.sort(A_var)[-30:])

print("\nB units with var > 1e-6:", np.sum(B_var > 1e-6))
print("B units with var > 1e-4:", np.sum(B_var > 1e-4))
print("B units with var > 1e-3:", np.sum(B_var > 1e-3))
print("B top 30 var:", np.sort(B_var)[-30:])
