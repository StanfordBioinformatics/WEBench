# WHY: Compute scaled source weights to bound state in [0,1] using max from pass_4
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']
p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]  # [4096, 48]

M = np.max(state, axis=0)
M[M == 0] = 1.0  # avoid div by zero
s = 1.0 / M

# Compute scaled weights
W_new = np.zeros((48, 48))
for i in range(48):
    for j in range(48):
        W_new[i, j] = W[i, j] * s[i] / s[j]

U_new = U * s[:, np.newaxis]
b_new = b * s
V_new = V / s[np.newaxis, :]

print("Max |W_new|:", np.max(np.abs(W_new)))
print("Max |U_new|:", np.max(np.abs(U_new)))
print("Max |b_new|:", np.max(np.abs(b_new)))
print("Max |V_new|:", np.max(np.abs(V_new)))

# Check scaled state max
h_new = state * s[np.newaxis, :]
print("Max h_new:", np.max(h_new))
print("Number of units with max h_new = 1:", np.sum(np.max(h_new, axis=0) == 1))
