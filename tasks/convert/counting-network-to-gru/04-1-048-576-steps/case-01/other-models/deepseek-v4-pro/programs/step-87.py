# WHY: Compute optimal G and epsilon_i to satisfy all constraints and minimize error
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']; V = pub['V']; c = pub['c']
n = 48; M = 2**20

# Load pass_4 data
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

# Identify dead units (state always 0)
state_max = np.max(state4, axis=0)
dead = (state_max == 0)
p_max_pos[dead] = 1.0  # irrelevant, set to 1

# For each unit j, compute max incoming |W|
max_in_W = np.zeros(n)
for j in range(n):
    for i in range(n):
        if W[i,j] != 0:
            max_in_W[j] = max(max_in_W[j], abs(W[i,j]))

# Constraint from V: epsilon_i >= max_j |V_ji| / M
max_V = np.max(np.abs(V), axis=0)  # max over outputs for each unit
eps_min_V = max_V / M

# We want to choose epsilon_i and G.
# Let's parameterize epsilon_i = scale_i * p_max_pos_i^{-1}? Actually we want epsilon_i * p_max_i <= delta.
# We can set delta_target = 0.1 (so tanh is linear within 0.1, error ~ 0.1^3/3 = 3.3e-4).
# But output error amplifies: V_GRU * state_error = (V/eps) * (eps^3 p^3/3) = V * eps^2 * p^3/3.
# With eps = delta / p_max, error = V * delta^2 * p_max / 3.
# To have error < 1e-4 for all outputs, we need delta^2 < 3e-4 / (V * p_max) for all active units.
# For unit 32: V is 0, so no direct error. For unit 30: V=0. For unit 1: V max=32, p_max=0.0625. delta^2 < 3e-4/(32*0.0625)=3e-4/2=1.5e-4 => delta < 0.012. So delta=0.01 works for unit 1.
# For unit 0: V max=0.125, p_max=15.875. delta^2 < 3e-4/(0.125*15.875)=3e-4/1.98=1.5e-4 => delta<0.012.
# For unit 32: no V, but it affects others through W. The error propagation could be larger. We'll be conservative and set delta = 0.001.
delta = 0.001

# Initial epsilon_i = delta / p_max_pos_i (for active units)
epsilon = np.ones(n)
for i in range(n):
    if p_max_pos[i] > 0:
        epsilon[i] = delta / p_max_pos[i]
    else:
        epsilon[i] = 1.0  # dead

# Ensure epsilon_i >= eps_min_V
epsilon = np.maximum(epsilon, eps_min_V)

# Now choose G as large as possible such that for all i,j: G * |W[i,j]| / epsilon_j <= M
# => G <= M * epsilon_j / |W[i,j]| for all edges.
G = M
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            limit = M * epsilon[j] / abs(W[i,j])
            if limit < G:
                G = limit

print("Initial G:", G)
# If G is too small, the sigmoid gate will be soft, causing errors for small p. We need G * |p_min_active| >= 5 (say) for the gate to be sharp. 
# The smallest positive p that should turn on a unit: from pass_4, min positive p values: for unit 10, p_min_pos = 0.00390625; unit 18, 0.00390625; unit 37, 0.0009765625; unit 38, 0.00048828125. 
# With G=500, G * 0.000488 = 0.244, sigmoid = 0.56, not sharp. We need larger G.
# To increase G, we need larger epsilon_j. We can increase epsilon_j by reducing delta? But epsilon_j = delta / p_max_j; increasing delta increases epsilon_j. But increasing delta increases tanh error. 
# We can increase epsilon_j without increasing delta by scaling up epsilon for units with small p_max? Actually epsilon_j is already delta/p_max_j. If we increase epsilon_j, we must either increase delta or decrease p_max_j (impossible). So we need to balance.
# Maybe we can use a different strategy: make the reset gate independent of the state scaling? The reset gate uses pre-activation p directly (not scaled by epsilon). The formula: r_i = sigmoid( W_ir x + b_ir + W_hr h_prev ). We set W_hr[i,j] = G * W[i,j] / epsilon_j, so that W_hr h_prev = G * sum_j W[i,j] * (h_prev_j / epsilon_j). But h_prev_j = epsilon_j * ReLU(p_j). So h_prev_j / epsilon_j = ReLU(p_j). Thus W_hr h_prev = G * sum_j W[i,j] ReLU(p_j). And W_ir x + b_ir = G * (U_i x + b_i). So the gate pre-activation is exactly G * p_i. That's good! The reset gate input is G * p_i, independent of epsilon. So the sharpness depends only on G. The constraint on G is from the weight W_hr[i,j] = G * W[i,j] / epsilon_j <= M. So epsilon_j >= G * |W[i,j]| / M. For fixed G, we need epsilon_j to be at least that. Since epsilon_j is also used for the candidate scaling, we can increase epsilon_j beyond delta/p_max_j, but then the tanh argument epsilon_j * p_max_j may exceed delta, causing saturation. Saturation of tanh is okay as long as it saturates to the correct value? Actually if epsilon_j * p_j is large, tanh saturates to 1, but we want h_j^g = epsilon_j * ReLU(p_j). If ReLU(p_j) = p_j (positive), then we want h_j^g = epsilon_j * p_j. If epsilon_j * p_j is large, tanh gives ~1, not epsilon_j * p_j. So we can't let it saturate. So epsilon_j must be <= 1 / p_max_j (to keep argument <= 1). Actually we can allow argument up to say 3, where tanh(3) ≈ 0.995, close to 1. If we set epsilon_j such that epsilon_j * p_max_j = 3, then tanh gives ~1, but we need epsilon_j * p_max_j (which could be up to 3). The target state is epsilon_j * p_j. If we let it saturate, the state becomes constant 1 for large p, which is wrong. So we must avoid saturation.

Thus epsilon_j is bounded above by 1/p_max_j (or a bit more if we accept error). So G is bounded by (1/p_max_j) * M / |W| for each edge. That limit is fixed by the source weights and M. Let's compute the maximum possible G.

For each edge i->j (i depends on j), G <= M * epsilon_j / |W[i,j]| <= M / (p_max_j * |W[i,j]|) (if we set epsilon_j = 1/p_max_j). So G_max = min_{i,j} M / (p_max_j * |W[i,j]|). Let's compute that.

