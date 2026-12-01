# WHY: Build candidate with z = sigmoid(-L*pre) to mask ungated input error when h_prev=0
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n_src = 52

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

# Absorb unit 2
for j in [4, 16, 31, 36, 49]:
    b_orig[j] += W_orig[j, 2] * 2
W_orig[:, 2] = 0

# Drop units 1,2,32,36 (always zero or absorbed)
keep_src = [i for i in range(n_src) if i not in [1, 2, 32, 36]]
H = 51
# GRU 0,1,2 for inputs x0,x1,x2; GRU 3..50 for state units
src_to_gru = {}
for idx, src in enumerate(keep_src):
    src_to_gru[src] = idx + 3

S_x = 0.01

# Estimate max_h_orig
max_h_orig = np.ones(n_src) * 2.0
max_h_orig[27] = 150
max_h_orig[33] = 300
max_h_orig[21] = 1
max_h_orig[0] = 2

max_pre = np.zeros(n_src)
for i in range(n_src):
    max_pre[i] = np.sum(np.abs(W_orig[i,:]) * max_h_orig) + np.sum(np.abs(U_orig[i])) + np.abs(b_orig[i])

min_pre = np.zeros(n_src)
for i in range(n_src):
    if U_orig[i,2] != 0:
        min_pre[i] = abs(U_orig[i,2]) / 128.0
    elif np.any(U_orig[i,:2] != 0):
        min_pre[i] = 1.0
    else:
        min_pre[i] = 1.0
min_pre[max_pre == 0] = 1.0

S = np.minimum(0.05 / np.maximum(max_pre, 1e-6), 0.02)
S[max_pre == 0] = 0.01
L = np.where(min_pre >= 1, 15.0, 600.0)
L[np.all(U_orig == 0, axis=1)] = 15.0

# Enforce weight limits
max_w = 1e6
for _ in range(30):
    changed = False
    for i in keep_src:
        gi = src_to_gru[i]
        if L[i] * abs(b_orig[i]) > max_w:
            L[i] = max_w / (abs(b_orig[i]) + 1e-12)
            changed = True
        if S[i] * abs(b_orig[i]) > max_w:
            S[i] = max_w / (abs(b_orig[i]) + 1e-12)
            changed = True
        vmax = np.max(np.abs(V_orig[:, i]))
        if vmax > 0 and vmax / S[i] > max_w:
            S[i] = vmax / max_w
            changed = True
        for j in keep_src:
            w = W_orig[i, j]
            if w != 0:
                gj = src_to_gru[j]
                if L[i] * abs(w) / S[j] > max_w:
                    need = L[i] * abs(w) / max_w
                    if need <= 0.05 / max_pre[j]:
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        L[i] = max_w * S[j] / abs(w)
                        changed = True
                if S[i] * abs(w) / S[j] > max_w:
                    need = S[i] * abs(w) / max_w
                    if need <= 0.05 / max_pre[j]:
                        S[j] = max(S[j], need)
                        changed = True
                    else:
                        S[i] = max_w * S[j] / abs(w)
                        changed = True
        for k in range(3):
            u = U_orig[i, k]
            if u != 0:
                if L[i] * abs(u) / S_x > max_w:
                    L[i] = max_w * S_x / abs(u)
                    changed = True
                if S[i] * abs(u) / S_x > max_w:
                    S[i] = max_w * S_x / abs(u)
                    changed = True
    if not changed:
        break

# Build GRU
W_ih = np.zeros((3*H, 3))
W_hh = np.zeros((3*H, H))
b_ih = np.zeros(3*H)
b_hh = np.zeros(3*H)
V_gr = np.zeros((4, H))
c_gr = c_orig.copy()

C = 10.0  # sigmoid shift

# Input units (0,1,2): store x
for k in range(3):
    gi = k
    # r = 1 always
    W_ih[gi, k] = 0; b_ih[gi] = 1000.0
    W_hh[gi, :] = 0; b_hh[gi] = 0.0
    # z = 0 always
    W_ih[H+gi, :] = 0; b_ih[H+gi] = -1000.0
    W_hh[H+gi, :] = 0; b_hh[H+gi] = 0.0
    # n = tanh(S_x * x_k)
    W_ih[2*H+gi, k] = S_x; b_ih[2*H+gi] = 0.0
    W_hh[2*H+gi, :] = 0; b_hh[2*H+gi] = 0.0

# State units
for src_i in keep_src:
    gi = src_to_gru[src_i]
    
    # Reset gate r: sig( L*(pre) - C )
    W_ih[gi, :] = 0
    b_ih[gi] = -C
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[gi, gj] = L[src_i] * w / S[src_j]
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[gi, k] = L[src_i] * u / S_x  # connect to input units
    b_hh[gi] = L[src_i] * b_orig[src_i]
    
    # Update gate z: z = sig( -L*(pre) - C ) => z≈1 when pre<0, z≈0 when pre>0
    W_ih[H+gi, :] = 0
    b_ih[H+gi] = -C
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[H+gi, gj] = -L[src_i] * w / S[src_j]  # negative of r's weights
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[H+gi, k] = -L[src_i] * u / S_x
    b_hh[H+gi] = -L[src_i] * b_orig[src_i]  # negative bias
    
    # Candidate n: n = tanh( S * pre )
    W_ih[2*H+gi, :] = S[src_i] * U_orig[src_i, :]  # ungated input part
    b_ih[2*H+gi] = S[src_i] * b_orig[src_i]
    for src_j in keep_src:
        w = W_orig[src_i, src_j]
        if w != 0:
            gj = src_to_gru[src_j]
            W_hh[2*H+gi, gj] = S[src_i] * w / S[src_j]  # gated recurrent part
    for k in range(3):
        u = U_orig[src_i, k]
        if u != 0:
            W_hh[2*H+gi, k] = 0  # no extra from input units, already in W_ih
    b_hh[2*H+gi] = 0.0  # recurrent bias already in b_ih? Actually b_hn is added inside r*... So we set b_hh=0 and put bias in b_ih.

# Output layer
for src_j in keep_src:
    gj = src_to_gru[src_j]
    for out_idx in range(4):
        v = V_orig[out_idx, src_j]
        if v != 0:
            V_gr[out_idx, gj] = v / S[src_j]

# Check weights
limit = 2**20
print("Max weights:")
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V_gr), ('c', c_gr)]:
    m = np.max(np.abs(arr))
    print(f"  {name}: {m}")
    if m > limit:
        print(f"  WARNING: exceeds limit!")

np.savez('/work/candidate4.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_gr, c=c_gr)
print("Saved candidate4.npz")
