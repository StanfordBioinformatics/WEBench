# WHY: Compute per-unit scaling factors and build correct GRU with input units
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52

# Step 1: clean weights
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
W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]
c_orig = source_c

# Absorb unit 2
for j in [4, 16, 31, 36, 49]:
    b_orig[j] += W_orig[j, 2] * 2
W_orig[:, 2] = 0

# Drop units that are always zero: 1, 32, 36, and also 2 (already absorbed)
# We'll also drop 2 from the mapping.
keep_src = [i for i in range(n_src) if i not in [1, 2, 32, 36]]
print("Keeping source units:", keep_src)
print("Number:", len(keep_src))  # should be 48

# Map: GRU units 0,1,2 for inputs; 3..50 for state units
H = 51
src_to_gru = {}
for idx, src in enumerate(keep_src):
    src_to_gru[src] = idx + 3

# Set S_x for input units
S_x = 0.01

# Estimate max_h_orig for each unit (original scale)
# We'll use bounds: most units max 2, counters max 150/300
max_h_orig = np.ones(n_src) * 2.0
max_h_orig[27] = 150
max_h_orig[33] = 300
max_h_orig[0] = 2
# Unit 21 can be 1 (comparator output)
max_h_orig[21] = 1
# Unit 38,43,51: up to 2
# etc.

# Compute max_pre for each unit
max_pre = np.zeros(n_src)
for i in range(n_src):
    max_pre[i] = (np.sum(np.abs(W_orig[i, :]) * max_h_orig) + 
                  np.sum(np.abs(U_orig[i])) + np.abs(b_orig[i]))

# Compute min_pre (non-zero absolute)
min_pre = np.zeros(n_src)
for i in range(n_src):
    if U_orig[i, 2] != 0:
        min_pre[i] = abs(U_orig[i, 2]) / 128.0
    elif np.any(U_orig[i, :2] != 0):
        min_pre[i] = 1.0  # x0,x1 changes by 2, but min non-zero is 1? Actually if U=±1, the contribution is ±1 or ±(x0-x1) which can be 0,2,-2. The minimum non-zero absolute is 2? Wait, if U=[1,-1,0], then U·x = x0 - x1. Since x0,x1 ∈ {±1}, x0-x1 ∈ {-2,0,2}. So min non-zero absolute is 2. But we also have bias. The pre = sum + bias. The minimum non-zero pre might be 1 if bias makes it odd. We'll conservatively use 1.
        min_pre[i] = 1.0
    else:
        # no input, pre depends only on states
        min_pre[i] = 1.0  # states are integers
# For units with max_pre == 0, set min_pre=1 to avoid division by zero
min_pre[max_pre == 0] = 1.0

# Initial S_i: S_i = 0.05 / max_pre_i, capped at 0.02
S = np.minimum(0.05 / np.maximum(max_pre, 1e-6), 0.02)
# For units with max_pre == 0, set S=0.01
S[max_pre == 0] = 0.01

# Initial L_i: L_i = 12 / min_pre_i, capped at 5000
L = np.minimum(12.0 / np.maximum(min_pre, 1e-6), 5000.0)

# Now we need to check constraints for edges between kept units and inputs.
# We'll iteratively adjust S and L to satisfy weight limits.
# Constraint: for each edge i->j (i is source, j is target), 
# W_hr = L[i] * |W_orig[i,j]| / S[j] <= 1e6
# W_hn = S[i] * |W_orig[i,j]| / S[j] <= 1e6
# Also for input edges: L[i] * |U_orig[i,k]| / S_x <= 1e6
# And b_hr = L[i] * |b_orig[i]| <= 1e6
# b_hn = S[i] * |b_orig[i]| <= 1e6
# V_GRU = |V_orig[:,i]| / S[i] <= 1e6

# We'll write a loop to reduce L[i] or increase S[j] when constraints violated.

max_weight = 1e6
for _ in range(20):  # iterate to converge
    changed = False
    for i in keep_src:
        gi = src_to_gru[i]
        # Check b_hr
        if L[i] * abs(b_orig[i]) > max_weight:
            L[i] = max_weight / (abs(b_orig[i]) + 1e-12)
            changed = True
        # Check b_hn
        if S[i] * abs(b_orig[i]) > max_weight:
            S[i] = max_weight / (abs(b_orig[i]) + 1e-12)
            changed = True
        # Check V_GRU
        vmax = np.max(np.abs(V_orig[:, i]))
        if vmax > 0 and vmax / S[i] > max_weight:
            S[i] = vmax / max_weight
            changed = True
        # Check edges to other state units
        for j in keep_src:
            w = W_orig[i, j]
            if w != 0:
                gj = src_to_gru[j]
                # W_hr
                if L[i] * abs(w) / S[j] > max_weight:
                    # increase S[j] or decrease L[i]
                    # prefer to increase S[j] if possible (up to limit)
                    need = L[i] * abs(w) / max_weight
                    if need <= 0.05 / max_pre[j]:  # can increase S[j] without breaking linearity
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        L[i] = max_weight * S[j] / abs(w)
                        changed = True
                # W_hn
                if S[i] * abs(w) / S[j] > max_weight:
                    need = S[i] * abs(w) / max_weight
                    if need <= 0.05 / max_pre[j]:
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        S[i] = max_weight * S[j] / abs(w)
                        changed = True
        # Check edges to input units
        for k in range(3):
            u = U_orig[i, k]
            if u != 0:
                if L[i] * abs(u) / S_x > max_weight:
                    L[i] = max_weight * S_x / abs(u)
                    changed = True
                if S[i] * abs(u) / S_x > max_weight:
                    S[i] = max_weight * S_x / abs(u)
                    changed = True
    if not changed:
        break

print("Final S and L:")
for i in keep_src:
    print(f"  src {i:2d} -> GRU {src_to_gru[i]:2d}: S={S[i]:.6e}, L={L[i]:.6e}")

# Build GRU weights
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = c_orig.copy()

# Input units (0,1,2)
for k in range(3):
    gi = k
    # r = 1 always
    W_ih[gi, k] = 0
    b_ih[gi] = 1000.0
    W_hh[gi, :] = 0
    b_hh[gi] = 0.0
    # z = 0 always
    W_ih[H + gi, :] = 0
    b_ih[H + gi] = -1000.0
    W_hh[H + gi, :] = 0
    b_hh[H + gi] = 0.0
    # n = tanh(S_x * x_k)
    W_ih[2*H + gi, k] = S_x
    b_ih[2*H + gi] = 0.0
    W_hh[2*H + gi, :] = 0
    b_hh[2*H + gi] = 0.0

# State units
for src_i in keep_src:
    gi = src_to_gru[src_i]
    
    # Reset gate r
    # r = sig( L * (sum W_orig h_orig + U_orig x + b_orig) )
    # We implement via W_hr (to state and input units) and b_hr.
    W_ih[gi, :] = 0  # no direct input to r (all via W_hr)
    b_ih[gi] = 0.0
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[gi, gj] = L[src_i] * w / S[src_j]
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[gi, k] = L[src_i] * u / S_x  # input units 0,1,2
    b_hh[gi] = L[src_i] * b_orig[src_i]
    
    # Update gate z: z = 0 always
    W_ih[H + gi, :] = 0
    b_ih[H + gi] = -1000.0
    W_hh[H + gi, :] = 0
    b_hh[H + gi] = 0.0
    
    # Candidate n
    # n = tanh( r * ( sum W_hn h + b_hn ) )
    W_ih[2*H + gi, :] = 0
    b_ih[2*H + gi] = 0.0
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[2*H + gi, gj] = S[src_i] * w / S[src_j]
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[2*H + gi, k] = S[src_i] * u / S_x
    b_hh[2*H + gi] = S[src_i] * b_orig[src_i]

# Output layer
for src_j in keep_src:
    gj = src_to_gru[src_j]
    for out_idx in range(4):
        v = V_orig[out_idx, src_j]
        if v != 0:
            V_gr[out_idx, gj] = v / S[src_j]
# Input units don't contribute to output, V_gr to them is 0.

# Check max weights
print("\nMax abs weights:")
print("W_ih:", np.max(np.abs(W_ih)))
print("W_hh:", np.max(np.abs(W_hh)))
print("b_ih:", np.max(np.abs(b_ih)))
print("b_hh:", np.max(np.abs(b_hh)))
print("V_gr:", np.max(np.abs(V_gr)))
print("c_gr:", np.max(np.abs(c_gr)))

limit = 2**20
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V_gr', V_gr), ('c_gr', c_gr)]:
    if np.any(np.abs(arr) > limit):
        print(f"WARNING: {name} exceeds limit! Max = {np.max(np.abs(arr))}")

# Save
np.savez('/work/candidate3.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("\nSaved candidate3.npz")
