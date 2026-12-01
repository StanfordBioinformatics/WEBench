# WHY: Compute scaling factors s_i balancing V limits and p ranges, then build and test GRU
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']; c = pub['c']
n = 48
M = 2**20

# Load max/min p from pass_4 (4096 steps)
p4 = np.load('/work/pass_4.npz')
state4 = p4['source__state'][0]
inputs4 = np.load('/work/inputs_4096.npy')[0]

# Compute pre-activations p for pass_4
T = len(inputs4)
p = np.zeros((T, n))
h_prev = np.zeros(n)
for t in range(T):
    x = inputs4[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state4[t]

max_p = np.max(p, axis=0)  # max pre-activation (could be negative)
min_p = np.min(p, axis=0)  # min pre-activation (negative)
max_abs_p = np.maximum(np.abs(max_p), np.abs(min_p))

# Desired delta for tanh linearity: we want |p_i|/s_i <= delta
delta = 0.05  # target max argument to tanh
s_needed = max_abs_p / delta  # required s_i to keep p/s_i <= delta

# Limit from V: V_GRU = V * s_i <= M
max_V = np.max(np.abs(V), axis=0)  # max over outputs
max_V[max_V == 0] = 1e-10  # avoid division by zero
s_max_from_V = M / max_V

# Limit from W_hn: W_hn[i,j] = W[i,j] * s_j / s_i <= M. 
# This is a constraint on ratios. We'll handle by iteratively reducing s_i.

# Also limit from W_in: W_in[i] = U[i] / s_i <= M. Since |U| is small, this is usually fine.
# Limit from b_in: b[i] / s_i <= M.

# Start with s = s_needed, but capped by s_max_from_V
s = np.minimum(s_needed, s_max_from_V)

# For units with no V and no max_p? Some units have max_p=0 and min_p=0 (dead). Set s=1.
dead_units = (max_abs_p == 0)
s[dead_units] = 1.0

# Iteratively enforce W_hn constraints: for each i,j, s_j <= s_i * M / |W[i,j]|
for _ in range(100):
    s_old = s.copy()
    for i in range(n):
        for j in range(n):
            if W[i,j] != 0:
                limit = s[i] * M / abs(W[i,j])
                if s[j] > limit:
                    s[j] = limit
    if np.allclose(s, s_old):
        break

# Also enforce W_in and b_in limits
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            limit = abs(U[i,k]) / M  # s_i must be >= |U|/M, but s_i is positive, so this is a lower bound? Actually W_in = U/s_i <= M => s_i >= |U|/M.
            if s[i] < abs(U[i,k]) / M:
                s[i] = abs(U[i,k]) / M
    if b[i] != 0:
        if s[i] < abs(b[i]) / M:
            s[i] = abs(b[i]) / M

print("s min:", s.min(), "max:", s.max())
print("Number of units with s = s_max_from_V:", np.sum(s >= s_max_from_V * 0.99))

# Build GRU weights
W_hn = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        W_hn[i, j] = W[i, j] * s[j] / s[i]

W_in = U / s[:, np.newaxis]
b_in = b / s
b_hn = np.zeros(n)

# Gates: r=1, z=0
W_ir = np.zeros((n, 3)); b_ir = np.full(n, 10.0)
W_hr = np.zeros((n, n)); b_hr = np.zeros(n)
W_iz = np.zeros((n, 3)); b_iz = np.full(n, -10.0)
W_hz = np.zeros((n, n)); b_hz = np.zeros(n)

# Stack
W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)
W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)
b_ih = np.concatenate([b_ir, b_iz, b_in])
b_hh = np.concatenate([b_hr, b_hz, b_hn])

# V and c: V_GRU = V * s
V_out = V * s[np.newaxis, :]
c_out = c.copy()

# Check limits
max_W_ih = np.max(np.abs(W_ih))
max_W_hh = np.max(np.abs(W_hh))
max_b_ih = np.max(np.abs(b_ih))
max_b_hh = np.max(np.abs(b_hh))
max_V = np.max(np.abs(V_out))
print("Max |W_ih|:", max_W_ih)
print("Max |W_hh|:", max_W_hh)
print("Max |b_ih|:", max_b_ih)
print("Max |b_hh|:", max_b_hh)
print("Max |V|:", max_V)
print("All within M:", all(x <= M for x in [max_W_ih, max_W_hh, max_b_ih, max_b_hh, max_V]))

# Save candidate
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out, c=c_out)
print("Saved candidate to /work/answer.npz")
