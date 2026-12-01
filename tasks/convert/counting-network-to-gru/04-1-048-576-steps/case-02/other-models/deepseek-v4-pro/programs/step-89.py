# WHY: Implement z-gating GRU: 51 state units, no dedicated input units, drop unit 1.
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
c_orig = source_c.copy()

# Keep all units except 1 (assumed dead). Unit 2 is kept.
keep_src = [i for i in range(n_src) if i != 1]
assert len(keep_src) == 51

H = 51
src_to_gru = {src: idx for idx, src in enumerate(keep_src)}

# Maximum original state bounds
max_h_orig = np.ones(n_src) * 2.0
max_h_orig[27] = 150
max_h_orig[33] = 300
max_h_orig[21] = 1

max_pre = np.zeros(n_src)
for i in range(n_src):
    max_pre[i] = (np.sum(np.abs(W_orig[i, :]) * max_h_orig) +
                  np.sum(np.abs(U_orig[i])) + np.abs(b_orig[i]))

min_pre = np.zeros(n_src)
for i in range(n_src):
    if U_orig[i, 2] != 0:
        min_pre[i] = abs(U_orig[i, 2]) / 128.0
    elif np.any(U_orig[i, :2] != 0):
        min_pre[i] = 1.0
    else:
        min_pre[i] = 1.0
min_pre[max_pre == 0] = 1.0

S = np.minimum(0.04 / np.maximum(max_pre, 1e-6), 0.02)
S[max_pre == 0] = 0.01
L = 12.0 / np.maximum(min_pre, 1e-12)
L = np.minimum(L, 5000.0)
L[np.all(U_orig == 0, axis=1)] = 15.0

max_w = 1e6
for _ in range(50):
    changed = False
    for i in keep_src:
        gi = src_to_gru[i]
        if abs(L[i] * b_orig[i]) > max_w:
            L[i] = max_w / (abs(b_orig[i]) + 1e-12); changed = True
        if abs(S[i] * b_orig[i]) > max_w:
            S[i] = max_w / (abs(b_orig[i]) + 1e-12); changed = True
        vmax = np.max(np.abs(V_orig[:, i]))
        if vmax > 0 and vmax / S[i] > max_w:
            S[i] = vmax / max_w; changed = True
        for j in keep_src:
            w = W_orig[i, j]
            if w != 0:
                gj = src_to_gru[j]
                if L[i] * abs(w) / S[j] > max_w:
                    need = L[i] * abs(w) / max_w
                    if need <= 0.04 / max_pre[j]:
                        S[j] = max(S[j], need); changed = True
                    else:
                        L[i] = max_w * S[j] / abs(w); changed = True
                if S[i] * abs(w) / S[j] > max_w:
                    need = S[i] * abs(w) / max_w
                    if need <= 0.04 / max_pre[j]:
                        S[j] = max(S[j], need); changed = True
                    else:
                        S[i] = max_w * S[j] / abs(w); changed = True
        for k in range(3):
            u = U_orig[i, k]
            if u != 0:
                if L[i] * abs(u) > max_w:  # W_ih direct
                    L[i] = max_w / (abs(u) + 1e-12); changed = True
                if S[i] * abs(u) > max_w:
                    S[i] = max_w / (abs(u) + 1e-12); changed = True
    if not changed:
        break

# Build GRU with z-gating
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = c_orig.copy()

C = 12.0

for src_i in keep_src:
    gi = src_to_gru[src_i]
    
    # Reset gate: r = 1 always
    W_ih[gi, :] = 0.0; b_ih[gi] = 1000.0
    W_hh[gi, :] = 0.0; b_hh[gi] = 0.0
    
    # Update gate: z = sig( -L_i * pre - C )
    W_ih[H + gi, :] = -L[src_i] * U_orig[src_i, :]
    b_ih[H + gi] = -L[src_i] * b_orig[src_i] - C
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[H + gi, gj] = -L[src_i] * w / S[src_j]
    b_hh[H + gi] = 0.0  # bias already in b_ih
    
    # Candidate: n = tanh( S_i * pre )
    W_ih[2*H + gi, :] = S[src_i] * U_orig[src_i, :]
    b_ih[2*H + gi] = S[src_i] * b_orig[src_i]
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[2*H + gi, gj] = S[src_i] * w / S[src_j]
    b_hh[2*H + gi] = 0.0

# Output layer
for src_j in keep_src:
    gj = src_to_gru[src_j]
    for out_idx in range(4):
        v = V_orig[out_idx, src_j]
        if v != 0:
            V_gr[out_idx, gj] = v / S[src_j]

# Check limits
limit = 2**20
print("Max weights:")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V_gr), ('c', c_gr)]:
    m = np.max(np.abs(arr))
    print(f"  {name}: {m:.2f}")
    if m > limit:
        print(f"    EXCEEDS LIMIT!")

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("Saved answer.npz")
