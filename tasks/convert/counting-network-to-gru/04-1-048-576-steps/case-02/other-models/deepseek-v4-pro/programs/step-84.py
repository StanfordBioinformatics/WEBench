# WHY: Build the final correct GRU with dedicated input units (3) and 48 state units, total 51.
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52

# Clean weights
def is_pow2(x):
    if x == 0: return False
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

# Absorb unit 2 (constant 2) into biases of its targets
for j in [4, 16, 31, 36, 49]:
    b_orig[j] += W_orig[j, 2] * 2  # W_orig[j,2] = -1
W_orig[:, 2] = 0
# After absorption, unit 36 has b=0 and receives from none, so always 0.
# Unit 32 receives from 11 and 36, both <=2, bias -2, so always 0.
# Unit 1 receives from self, 32, 36, all 0, so always 0.

# Drop units 1, 2, 32, 36 (4 units). Keep the other 48.
keep_src = [i for i in range(n_src) if i not in [1, 2, 32, 36]]
assert len(keep_src) == 48

# GRU mapping: 0,1,2 -> input units (x0,x1,x2)
# 3..50 -> state units (48 units)
H = 51
src_to_gru = {}
for idx, src in enumerate(keep_src):
    src_to_gru[src] = idx + 3

S_x = 0.01  # scaling for input units

# Estimate max original state for each unit (bounds for weight scaling)
max_h_orig = np.ones(n_src) * 2.0  # default binary
max_h_orig[27] = 150   # counter 1
max_h_orig[33] = 300   # counter 2
max_h_orig[21] = 1     # comparator
max_h_orig[0] = 2
max_h_orig[12] = 2     # pulse
max_h_orig[38] = 2
max_h_orig[51] = 2
max_h_orig[43] = 2
# Unit 3,39 etc: max 2

# Compute max_pre for each unit (upper bound on |pre|)
max_pre = np.zeros(n_src)
for i in range(n_src):
    max_pre[i] = (np.sum(np.abs(W_orig[i, :]) * max_h_orig) + 
                  np.sum(np.abs(U_orig[i])) + np.abs(b_orig[i]))

# Compute min_pre (smallest non-zero |pre|) for each unit
min_pre = np.zeros(n_src)
for i in range(n_src):
    if U_orig[i, 2] != 0:
        min_pre[i] = abs(U_orig[i, 2]) / 128.0  # affected by x2
    elif np.any(U_orig[i, :2] != 0):
        min_pre[i] = 1.0  # x0,x1 changes by 2, but bias may make min step 1
    else:
        min_pre[i] = 1.0  # only states, all integers
min_pre[max_pre == 0] = 1.0

# Set scaling S_i for each source unit: tanh error < 1e-4/4 -> S*max_pre < 0.04
S = np.minimum(0.04 / np.maximum(max_pre, 1e-6), 0.02)
S[max_pre == 0] = 0.01

# Set L_i for reset/update gates: sigmoid error < 1e-4/4 -> L*min_pre > 12
L = 12.0 / np.maximum(min_pre, 1e-12)
L = np.minimum(L, 5000.0)  # cap to avoid huge L
L[np.all(U_orig == 0, axis=1)] = 15.0  # no input, coarse granularity

# Enforce weight limits: all entries <= 1e6
max_w = 1e6
for _ in range(50):
    changed = False
    for i in keep_src:
        gi = src_to_gru[i]
        # b_hr = L_i * b_orig[i]
        if abs(L[i] * b_orig[i]) > max_w:
            L[i] = max_w / (abs(b_orig[i]) + 1e-12)
            changed = True
        # b_hn = S_i * b_orig[i] (used in candidate)
        if abs(S[i] * b_orig[i]) > max_w:
            S[i] = max_w / (abs(b_orig[i]) + 1e-12)
            changed = True
        # V_GRU = V_orig[:,i] / S_i
        vmax = np.max(np.abs(V_orig[:, i]))
        if vmax > 0 and vmax / S[i] > max_w:
            S[i] = vmax / max_w
            changed = True
        # edges to other state units
        for j in keep_src:
            w = W_orig[i, j]
            if w != 0:
                gj = src_to_gru[j]
                # W_hr = L_i * w / S_j
                if L[i] * abs(w) / S[j] > max_w:
                    need = L[i] * abs(w) / max_w
                    if need <= 0.04 / max_pre[j]:
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        L[i] = max_w * S[j] / abs(w)
                        changed = True
                # W_hz = L_i * w / S_j (for update gate)
                if L[i] * abs(w) / S[j] > max_w:
                    # same as above, already handled by L[i] or S[j]
                    pass
                # W_hn = S_i * w / S_j
                if S[i] * abs(w) / S[j] > max_w:
                    need = S[i] * abs(w) / max_w
                    if need <= 0.04 / max_pre[j]:
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        S[i] = max_w * S[j] / abs(w)
                        changed = True
        # edges to input units (U_orig contribution via gated recurrent)
        for k in range(3):
            u = U_orig[i, k]
            if u != 0:
                # W_hr to input unit k: L_i * u / S_x
                if L[i] * abs(u) / S_x > max_w:
                    L[i] = max_w * S_x / abs(u)
                    changed = True
                # W_hz to input unit k: L_i * u / S_x
                # W_hn to input unit k: S_i * u / S_x
                if S[i] * abs(u) / S_x > max_w:
                    S[i] = max_w * S_x / abs(u)
                    changed = True
    if not changed:
        break

print("Final S and L ranges:")
print(f"  S: min={S.min():.6e}, max={S.max():.6e}")
print(f"  L: min={L.min():.2f}, max={L.max():.2f}")

# Build GRU weight arrays
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = c_orig.copy()

# Shift constant for sigmoids to center at 0
C = 12.0  # sigmoid shift: sig(x - C) ≈ step(x) with margin

# Input units (0,1,2): h_k = S_x * x_k  (approximately, via tanh)
for k in range(3):
    gi = k
    # Reset gate: r = 1 always
    W_ih[gi, k] = 0.0
    b_ih[gi] = 1000.0  # large positive -> sig ≈ 1
    W_hh[gi, :] = 0.0
    b_hh[gi] = 0.0
    # Update gate: z = 0 always
    W_ih[H + gi, :] = 0.0
    b_ih[H + gi] = -1000.0
    W_hh[H + gi, :] = 0.0
    b_hh[H + gi] = 0.0
    # Candidate: n = tanh(S_x * x_k)
    W_ih[2*H + gi, k] = S_x
    b_ih[2*H + gi] = 0.0
    W_hh[2*H + gi, :] = 0.0
    b_hh[2*H + gi] = 0.0

# State units
for src_i in keep_src:
    gi = src_to_gru[src_i]
    
    # Pre-activation for unit i: pre = sum_j W_orig[i,j] * h_orig_j + sum_k U_orig[i,k] * x_k + b_orig[i]
    # We will implement this as:
    # r_i = sig( L_i * pre - C )   -> step function
    # z_i = sig( -L_i * pre - C )  -> 1 - step function (approximately)
    # n_i = tanh( S_i * pre )
    # h_i_new = (1 - z_i) * n_i + z_i * h_i_old ≈ step(pre) * n_i + (1-step(pre)) * h_i_old
    # If h_i_old is 0 when pre<0 (which holds for ReLU), then h_i_new ≈ step(pre) * S_i * pre = S_i * max(0, pre)
    # This works because when pre>0, h_i_old was >0 from previous step, and we update to new value;
    # when pre<0, h_i_old was 0 (since ReLU output is 0), and z_i≈1 keeps it 0.
    # The key is that h_i_old is exactly 0 whenever pre<0. This is true for the source ReLU network.
    
    # Reset gate r: r = sig( L_i * pre - C )
    W_ih[gi, :] = 0.0
    b_ih[gi] = -C
    # Connections from other state units
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[gi, gj] = L[src_i] * w / S[src_j]
    # Connections from input units (representing x_k)
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[gi, k] = L[src_i] * u / S_x
    b_hh[gi] = L[src_i] * b_orig[src_i]
    
    # Update gate z: z = sig( -L_i * pre - C )
    W_ih[H + gi, :] = 0.0
    b_ih[H + gi] = -C
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[H + gi, gj] = -L[src_i] * w / S[src_j]
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[H + gi, k] = -L[src_i] * u / S_x
    b_hh[H + gi] = -L[src_i] * b_orig[src_i]
    
    # Candidate n: n = tanh( S_i * pre )
    # n = tanh( W_in x + b_in + r * (W_hn h + b_hn) )
    # We set W_in = 0, b_in = 0, and put everything into the gated part (W_hn, b_hn).
    # Since we want n = tanh( S_i * pre ) when r=1, we set:
    W_ih[2*H + gi, :] = 0.0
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

# Output layer: y = V h + c
for src_j in keep_src:
    gj = src_to_gru[src_j]
    for out_idx in range(4):
        v = V_orig[out_idx, src_j]
        if v != 0:
            V_gr[out_idx, gj] = v / S[src_j]
# Input units don't contribute to output.

# Check weight limits
limit = 2**20
print("\nMax absolute weights:")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V_gr), ('c', c_gr)]:
    m = np.max(np.abs(arr))
    print(f"  {name}: {m:.2f}")
    if m > limit:
        print(f"    EXCEEDS LIMIT!")

# Check if any NaN or inf
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V_gr), ('c', c_gr)]:
    if np.any(~np.isfinite(arr)):
        print(f"  {name} has non-finite values!")

# Save as answer
np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("\nSaved answer.npz")
