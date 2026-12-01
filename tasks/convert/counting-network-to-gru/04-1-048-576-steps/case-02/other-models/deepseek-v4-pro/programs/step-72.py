# WHY: Analyze source network units to identify their roles
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

# Scaling factors
def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

eqs = []
for i in range(n):
    for j in range(n):
        w = source_W[i,j]
        if w != 0 and is_pow2(w):
            eqs.append((i, j, np.log2(np.abs(w))))

log_s = {i: None for i in range(n)}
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

log_s_arr = np.array([log_s[i] for i in range(n)])
s = 2.0 ** log_s_arr

W_orig = source_W * s[None, :] / s[:, None]
U_orig = source_U / s[:, None]
b_orig = source_b / s
V_orig = source_V * s[None, :]

# Absorb unit 2
for j in [4, 16, 31, 36, 49]:
    b_orig[j] += W_orig[j, 2] * 2
W_orig[:, 2] = 0

# For each unit, compute its activation rule in terms of inputs and other units.
# Since ReLU is max(0, pre), we can write each unit's state as:
# h_i = max(0, sum_j W_orig[i,j] h_j + U_orig[i] x + b_orig[i])

# Let's print for each unit its formula.
print("Unit formulas (after absorbing unit 2):")
for i in range(n):
    terms = []
    for j in range(n):
        w = W_orig[i, j]
        if w != 0:
            if w == 1:
                terms.append(f"h_{j}")
            elif w == -1:
                terms.append(f"-h_{j}")
            else:
                terms.append(f"{w}*h_{j}")
    for k in range(3):
        u = U_orig[i, k]
        if u != 0:
            if u == 1:
                terms.append(f"x{k}")
            elif u == -1:
                terms.append(f"-x{k}")
            else:
                terms.append(f"{u}*x{k}")
    if b_orig[i] != 0:
        terms.append(f"{b_orig[i]}")
    formula = " + ".join(terms) if terms else "0"
    print(f"  h_{i:2d} = max(0, {formula})")
