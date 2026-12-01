# WHY: Compute max state values from pass_4 and optimize scaling factors a_i for GRU to meet error bound
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
inputs = np.load('/work/inputs_4096.npy')[0]
pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']

# Compute pre-activations p
T = 4096
p = np.zeros((T, 48))
h_prev = np.zeros(48)
for t in range(T):
    x = inputs[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state[t]

max_p_pos = np.maximum(np.max(p, axis=0), 0)  # max positive p (set negative to 0)
print("Max positive p per unit:", max_p_pos)

M = 2**20
max_V_per_col = np.max(np.abs(V), axis=0)
print("Max V per column:", max_V_per_col)

# Initialize a_j from V constraint
a = np.ones(48) * M
for j in range(48):
    if max_V_per_col[j] > 0:
        a[j] = M / max_V_per_col[j]

# Enforce W constraints: a_j <= a_i * M / |W_ij|
W_abs = np.abs(W)
for _ in range(200):
    a_old = a.copy()
    for i in range(48):
        for j in range(48):
            if W_abs[i,j] > 0:
                limit = a[i] * M / W_abs[i,j]
                if a[j] > limit:
                    a[j] = limit
    if np.allclose(a, a_old, rtol=1e-12):
        break
print("Final a min:", a.min(), "max:", a.max())

# Compute error estimate per output
error_k = np.zeros(4)
for k in range(4):
    for j in range(48):
        if max_p_pos[j] > 0 and a[j] > 0:
            err = np.abs(V[k,j]) * (max_p_pos[j]**3) / (3 * a[j])
            error_k[k] += err
print("Estimated max error per output (from tanh approx):", error_k)
print("Required < 1e-4:", np.all(error_k < 1e-4))
