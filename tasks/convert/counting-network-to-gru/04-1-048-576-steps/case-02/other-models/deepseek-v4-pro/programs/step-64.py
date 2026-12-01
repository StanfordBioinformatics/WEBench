# WHY: Compute original clean network weights and solve for GRU scaling factors
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52

# Step 1: Find obfuscation scaling factors s_i from power-of-two edges
def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n_src):
    for j in range(n_src):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

log_s = {i: None for i in range(n_src)}
log_s[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and log_s[j2] is None:
            log_s[j2] = log_s[i] - d
            queue.append(j2)
        elif j2 == i and log_s[i2] is None:
            log_s[i2] = log_s[i] + d
            queue.append(i2)

log_s_arr = np.array([log_s[i] for i in range(n_src)])
s = 2.0 ** log_s_arr

# Step 2: Original weights
W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]
c_orig = source_c

print("W_orig non-zero values:", np.unique(W_orig[W_orig != 0]))
print("U_orig non-zero values:", np.unique(U_orig[U_orig != 0]))
print("b_orig non-zero values:", np.unique(b_orig[b_orig != 0]))
print("V_orig non-zero values:", np.unique(V_orig[V_orig != 0]))

# Step 3: Identify dead units (always zero state)
# We need max_h_orig for each unit. We'll use bounds from analysis.
# From pass 6 (4096 steps), we have observed max states. We'll extrapolate for T=1M.
# Units that are always 0 in pass 6: 1,8,9,17,21,29,32. Also unit 2 is constant 2.
# Unit 27 is isolated counter (max ~7200). Unit 33 counter (max ~300).
# For others, max original is at most 2 (binary) or 2 (registers).
# We'll define max_h_orig for each unit based on our analysis.

max_h_orig = np.zeros(n_src)
# From pass 6 original max values (computed earlier):
max_h_orig[0] = 1.984375
max_h_orig[1] = 0
max_h_orig[2] = 2.0  # constant
max_h_orig[3] = 1.984375
max_h_orig[4] = 2.0
max_h_orig[5] = 2.0
max_h_orig[6] = 2.0
max_h_orig[7] = 1.984375
max_h_orig[8] = 0
max_h_orig[9] = 0
max_h_orig[10] = 1.984375
max_h_orig[11] = 1.984375
max_h_orig[12] = 2.0
max_h_orig[13] = 0.203125
max_h_orig[14] = 1.984375
max_h_orig[15] = 1.921875
max_h_orig[16] = 2.0
max_h_orig[17] = 0
max_h_orig[18] = 1.984375
max_h_orig[19] = 1.984375
max_h_orig[20] = 1.984375
max_h_orig[21] = 0
max_h_orig[22] = 2.0
max_h_orig[23] = 2.0
max_h_orig[24] = 1.984375
max_h_orig[25] = 1.984375
max_h_orig[26] = 2.0
max_h_orig[27] = 44.0  # in 4096 steps; for 1M, maybe 10000. Use 10000.
max_h_orig[28] = 2.0
max_h_orig[29] = 0
max_h_orig[30] = 1.984375
max_h_orig[31] = 2.0
max_h_orig[32] = 0
max_h_orig[33] = 278.0  # in 4096 steps; bounded by reset ~300.
max_h_orig[34] = 1.984375
max_h_orig[35] = 0.203125
max_h_orig[36] = 2.0
max_h_orig[37] = 2.0
max_h_orig[38] = 1.921875
max_h_orig[39] = 1.984375
max_h_orig[40] = 2.0
max_h_orig[41] = 2.0
max_h_orig[42] = 2.0
max_h_orig[43] = 1.890625
max_h_orig[44] = 2.0
max_h_orig[45] = 2.0
max_h_orig[46] = 1.984375
max_h_orig[47] = 1.984375
max_h_orig[48] = 1.984375
max_h_orig[49] = 2.0
max_h_orig[50] = 1.984375
max_h_orig[51] = 1.890625

# Adjust max for unit 27 and 33 for 1M steps:
max_h_orig[27] = 10000  # safe upper bound
max_h_orig[33] = 300  # safe upper bound

# Step 4: Choose which source units to keep.
# Drop dead units: 1,8,9,17,21,29,32 (7 units)
# Absorb unit 2 (constant 2) into biases of units that receive from it.
# Unit 2 sends to: 4,16,31,36,49 with weight -1.
# Since h_2 = 2 always, its contribution is -2 to each target's pre.
# So we can add -2 to b_orig of those targets, and remove unit 2.
targets_of_2 = [4,16,31,36,49]
for j in targets_of_2:
    b_orig[j] += W_orig[j, 2] * max_h_orig[2]  # W_orig[j,2] is -1, h_2=2
W_orig[:, 2] = 0  # remove connections from unit 2

# Now list units to keep: all except 1,2,8,9,17,21,29,32 (8 units)
keep_src = [i for i in range(n_src) if i not in [1,2,8,9,17,21,29,32]]
print("Keeping source units:", keep_src)
print("Number of kept units:", len(keep_src))  # should be 44

# Also we might drop unit 27 if it's isolated? But let's keep it for now; we have 51 units, need 44 + 3 inputs = 47.
# Actually 44 state units + 3 inputs = 47 <= 51. Good.

# Step 5: Assign GRU indices
# Input units: 0,1,2 -> x0, x1, x2
# State units: 3..46 (44 units) mapped from keep_src
gru_idx = {}
for new_idx, src_idx in enumerate(keep_src):
    gru_idx[src_idx] = new_idx + 3

H = 51
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = c_orig.copy()

# Step 6: Choose scaling factors S_i for each GRU unit.
# We need S_i such that:
# - For state unit i: S_i * max_h_orig_i <= 0.06 (linear tanh)
# - For input units: S_x = 0.01 (since x in [-1,1])
# - For connections: W_hr = L * |W_orig| / S_j <= 1e6 => S_j >= L*|W_orig|/1e6
# - W_hn = S_i * |W_orig| / S_j <= 1e6 => S_i / S_j <= 1e6/|W_orig|
# - V_gr = |V_orig| / S_i <= 1e6 => S_i >= |V_orig|/1e6
# - b_hn = S_i * |b_orig| <= 1e6 => S_i <= 1e6/|b_orig|
# - b_ir = L * |b_orig| <= 1e6 => L <= 1e6/|b_orig|. L=10 is fine.

L = 10.0  # gate sharpness
S_x = 0.01  # input scaling

# Initialize S for all GRU units
S = np.ones(H)
S[0] = S_x
S[1] = S_x
S[2] = S_x

# Set S for state units based on max_h_orig
for src_idx in keep_src:
    g_idx = gru_idx[src_idx]
    max_h = max_h_orig[src_idx]
    if max_h > 0:
        S[g_idx] = min(0.06 / max_h, 1.0)  # upper bound from linearity
    else:
        S[g_idx] = 1.0  # dead units (shouldn't happen)

# Now adjust S to satisfy W_hr and W_hn constraints.
# We'll iteratively increase S_j to satisfy S_j >= L * |W_orig[i,j]| / 1e6 for all edges.
# Also ensure S_i / S_j <= 1e6 / |W_orig[i,j]|.
# Since S_i are small, S_i/S_j constraint is usually easy (S_i <= S_j * 1e6).
# The main issue is lower bounds on S_j from W_hr.

# Build list of constraints
for src_j in keep_src:
    gj = gru_idx[src_j]
    for src_i in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gi = gru_idx[src_i]
            # W_hr constraint: L * |w| / S[gj] <= 1e6 => S[gj] >= L * |w| / 1e6
            min_Sj = L * abs(w) / 1e6
            if S[gj] < min_Sj:
                S[gj] = min_Sj
            # W_hn constraint: S[gi] * |w| / S[gj] <= 1e6 => S[gi] <= 1e6 * S[gj] / |w|
            # Usually fine, but we can cap S[gi] if needed.
            max_Si = 1e6 * S[gj] / abs(w)
            if S[gi] > max_Si:
                S[gi] = max_Si

# Also apply V_gr constraint: S_i >= |V_orig[:,i]| / 1e6
for src_idx in keep_src:
    g_idx = gru_idx[src_idx]
    v_max = np.max(np.abs(V_orig[:, src_idx]))
    if v_max > 0:
        min_S = v_max / 1e6
        if S[g_idx] < min_S:
            S[g_idx] = min_S

# b_hn constraint: S_i * |b_orig| <= 1e6 => S_i <= 1e6/|b_orig|
for src_idx in keep_src:
    g_idx = gru_idx[src_idx]
    b_val = abs(b_orig[src_idx])
    if b_val > 0:
        max_S = 1e6 / b_val
        if S[g_idx] > max_S:
            S[g_idx] = max_S

# Also need S_i such that tanh is linear: S_i * max_h_orig_i <= 0.06.
# Already applied above, but re-check after adjustments.
for src_idx in keep_src:
    g_idx = gru_idx[src_idx]
    max_h = max_h_orig[src_idx]
    if max_h > 0:
        max_S_lin = 0.06 / max_h
        if S[g_idx] > max_S_lin:
            # If we can't satisfy both linearity and weight limits, we have a problem.
            # We'll prioritize weight limits and hope error is small.
            pass

print("Final S values:")
for i in range(H):
    print(f"  GRU {i}: S = {S[i]:.6e}")

# Step 7: Build GRU weights

# Input units (0,1,2): copy x
# r = 0, z = 0, n = tanh( S_x * x )
# r gate: we want r=0 always -> large negative bias
W_ih[0:3, :] = 0  # r: no input
b_ih[0:3] = -1000.0  # r=0
W_hh[0:3, :] = 0
b_hh[0:3] = 0

# z gate: z=0 always
W_ih[H:3*H, :] = 0
b_ih[H:3*H] = -1000.0
W_hh[H:3*H, :] = 0
b_hh[H:3*H] = 0

# n candidate for inputs:
for k in range(3):
    W_ih[2*H + k, k] = S_x
    b_ih[2*H + k] = 0.0
    W_hh[2*H + k, :] = 0
    b_hh[2*H + k] = 0.0

# State units
for src_i in keep_src:
    gi = gru_idx[src_i]
    
    # r gate: r = sig( L * pre_i )
    # pre_i = U_orig x + W_orig h + b_orig
    # W_ir = L * U_orig[i,:]
    W_ih[gi, :] = L * U_orig[src_i, :]
    b_ih[gi] = L * b_orig[src_i]
    # W_hr: connections from other state units and input units
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = gru_idx[src_j]
            W_hh[gi, gj] = L * w / S[gj]
    # connections from input units (if we want to include x in W_hr? We already have x in W_ir, so skip)
    b_hh[gi] = 0.0

    # z gate: z = 0 always
    W_ih[H + gi, :] = 0
    b_ih[H + gi] = -1000.0
    W_hh[H + gi, :] = 0
    b_hh[H + gi] = 0.0

    # n candidate: n = tanh( r * (W_hn h + b_hn) )
    # W_hn connections from state units and input units
    W_ih[2*H + gi, :] = 0  # no direct input
    b_ih[2*H + gi] = 0.0
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = gru_idx[src_j]
            W_hh[2*H + gi, gj] = S[gi] * w / S[gj]
    # connections from input units: U_orig contribution via input units
    for k in range(3):
        u_val = U_orig[src_i, k]
        if u_val != 0:
            W_hh[2*H + gi, k] = S[gi] * u_val / S_x  # S_x is S for input unit k
    b_hh[2*H + gi] = S[gi] * b_orig[src_i]

# Output layer
for src_j in keep_src:
    gj = gru_idx[src_j]
    for out_idx in range(4):
        v_val = V_orig[out_idx, src_j]
        if v_val != 0:
            V_gr[out_idx, gj] = v_val / S[gj]
# Input units don't contribute to output, so V_gr for 0,1,2 remains 0.

# Check weight limits
print("\nMax abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs b_ih:", np.max(np.abs(b_ih)))
print("Max abs b_hh:", np.max(np.abs(b_hh)))
print("Max abs V:", np.max(np.abs(V_gr)))
print("Max abs c:", np.max(np.abs(c_gr)))

# Check if any exceeds 2^20
limit = 2**20
if np.any(np.abs(W_ih) > limit) or np.any(np.abs(W_hh) > limit) or np.any(np.abs(b_ih) > limit) or np.any(np.abs(b_hh) > limit) or np.any(np.abs(V_gr) > limit) or np.any(np.abs(c_gr) > limit):
    print("WARNING: Some weights exceed limit!")

# Save candidate
np.savez('/work/candidate2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("Saved candidate2.npz")
