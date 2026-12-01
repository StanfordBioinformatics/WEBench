# WHY: Compute feasible scaling factors and build GRU
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']; c = pub['c']
n = 48; M = 2**20

# Load pass_4 data for p_max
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
p_max = np.max(p, axis=0)  # could be negative for dead units
p_max[p_max < 0] = 0

# Identify dead units (state always 0)
state_max = np.max(state4, axis=0)
dead = (state_max == 0)
print("Dead units:", np.where(dead)[0])

# Set epsilon_i
epsilon = np.ones(n)
for i in range(n):
    if p_max[i] > 0:
        epsilon[i] = min(1.0, 1.0 / p_max[i])  # state max <= 1
    else:
        epsilon[i] = 1.0  # dead units

# Set G (gate gain) - same for all units initially
G = 500.0

# Check W_hr constraint: G * |W_{i,j}| / epsilon_j <= M  => epsilon_j >= G * |W_{i,j}| / M
# We'll increase epsilon_j to satisfy this, but epsilon_j is bounded above by 1/p_max_j (to avoid saturation). 
# So we may need to reduce G.
# Let's find the required epsilon_j for each edge and see if feasible.
required_eps = np.ones(n) * 1e-10
for i in range(n):
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:  # if source unit j is not dead
            req = G * abs(W[i,j]) / M
            if req > required_eps[j]:
                required_eps[j] = req
print("Required epsilon_j from W_hr:")
for j in range(n):
    if required_eps[j] > epsilon[j]:
        print(f" unit {j}: need eps >= {required_eps[j]:.6f}, current {epsilon[j]:.6f}, p_max={p_max[j]:.4f}")

# If required > current, we can try to increase epsilon (if allowed) or reduce G.
# We'll adjust G to satisfy all.
max_ratio = 0
for i in range(n):
    for j in range(n):
        if W[i,j] != 0 and not dead[j]:
            # constraint: G * |W| / eps_j <= M  => G <= M * eps_j / |W|
            # Since eps_j <= 1/p_max_j, we have G <= M / (|W| * p_max_j)
            limit = M * epsilon[j] / abs(W[i,j])
            if limit < G:
                print(f"Edge {i}<-{j}: W={W[i,j]:.4f}, eps_j={epsilon[j]:.6f}, limit G={limit:.1f}")
                G = min(G, limit)

print("Adjusted G:", G)

# Now compute weights
W_hr = np.zeros((n, n))
W_hn = np.zeros((n, n))
W_ir = np.zeros((n, 3))
W_in = np.zeros((n, 3))
b_hr = np.zeros(n)
b_hn = np.zeros(n)
b_ir = np.zeros(n)
b_in = np.zeros(n)

for i in range(n):
    if dead[i]:
        continue
    # b_ir = G * b_i
    b_ir[i] = G * b[i]
    # b_hn = epsilon_i * b_i
    b_hn[i] = epsilon[i] * b[i]
    # W_ir = G * U_i
    W_ir[i] = G * U[i]
    # W_in = epsilon_i * U_i
    W_in[i] = epsilon[i] * U[i]
    
    for j in range(n):
        if W[i,j] != 0:
            if not dead[j]:
                W_hr[i,j] = G * W[i,j] / epsilon[j]
                W_hn[i,j] = epsilon[i] * W[i,j] / epsilon[j]
            # if j dead, its state is 0, so we don't need the connection (weight can be 0)

# Set gates: z=0 always
W_iz = np.zeros((n, 3))
b_iz = np.full(n, -10.0)
W_hz = np.zeros((n, n))
b_hz = np.zeros(n)

# V_GRU = V / epsilon (for each output)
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
if max_w > M:
    print("EXCEEDS M!")
else:
    print("Within M")

# Save
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_GRU, c=c_GRU)
print("Saved answer.npz")
