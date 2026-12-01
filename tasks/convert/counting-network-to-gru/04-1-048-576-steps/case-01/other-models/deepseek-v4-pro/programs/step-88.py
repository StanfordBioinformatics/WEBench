# WHY: Build GRU weights with gate-based ReLU approximation and save candidate
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']; c = pub['c']
n = 48; M = 2**20

# Load pass_4 for p_max and p_min_active
p4 = np.load('/work/pass_4.npz')
state4 = p4['source__state'][0]
inputs4 = np.load('/work/inputs_4096.npy')[0]
T = len(inputs4)
p = np.zeros((T, n))
h_prev = np.zeros(n)
for t in range(T):
    x = inputs4[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state4[t]
p_max_pos = np.max(p, axis=0)
p_max_pos[p_max_pos < 0] = 0
p_max_pos[p_max_pos == 0] = 1.0

# Dead units
state_max = np.max(state4, axis=0)
dead = (state_max == 0)

# Choose delta to balance tanh error and gate sharpness
delta = 0.5  # max tanh argument for active units

epsilon = np.ones(n)
for i in range(n):
    if not dead[i]:
        epsilon[i] = delta / p_max_pos[i]
    else:
        epsilon[i] = 1.0

# Compute max feasible G
G = M
for i in range(n):
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:
            limit = M * epsilon[j] / abs(W[i,j])
            if limit < G:
                G = limit
# Also limit from U: G <= M / max|U|, but max|U|=8 => 131072
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            limit = M / abs(U[i,k])
            if limit < G:
                G = limit
# From b: G <= M / max|b|, but max|b|=350 => 2995
for i in range(n):
    if b[i] != 0:
        limit = M / abs(b[i])
        if limit < G:
            G = limit

print("delta:", delta, "G:", G)

# Initialize GRU arrays
W_ir = np.zeros((n, 3)); b_ir = np.zeros(n)
W_hr = np.zeros((n, n)); b_hr = np.zeros(n)
W_iz = np.zeros((n, 3)); b_iz = np.full(n, -10.0)
W_hz = np.zeros((n, n)); b_hz = np.zeros(n)
W_in = np.zeros((n, 3)); b_in = np.zeros(n)
W_hn = np.zeros((n, n)); b_hn = np.zeros(n)

for i in range(n):
    if dead[i]:
        continue
    # reset gate
    b_ir[i] = G * b[i]
    W_ir[i] = G * U[i]
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:
            W_hr[i,j] = G * W[i,j] / epsilon[j]
            W_hn[i,j] = epsilon[i] * W[i,j] / epsilon[j]
    # candidate
    b_hn[i] = epsilon[i] * b[i]
    W_in[i] = epsilon[i] * U[i]

# V and c
V_GRU = np.zeros((4, n))
for j in range(4):
    for i in range(n):
        if V[j,i] != 0:
            V_GRU[j,i] = V[j,i] / epsilon[i]
c_GRU = c.copy()

# Stack
W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)
W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)
b_ih = np.concatenate([b_ir, b_iz, b_in])
b_hh = np.concatenate([b_hr, b_hz, b_hn])

max_w = max(np.abs(W_ih).max(), np.abs(W_hh).max(), np.abs(b_ih).max(), np.abs(b_hh).max(), np.abs(V_GRU).max())
print("Max weight:", max_w)
print("Within M?", max_w <= M)

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_GRU, c=c_GRU)
print("Saved answer.npz")
