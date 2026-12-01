# WHY: Print full state information for the cycle sequence to identify all active units and their values
import numpy as np

data = np.load('/work/pass_4.npz', allow_pickle=True)
states = data['source__state']
outputs = data['source__outputs']

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']
n = 52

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

x = {i: None for i in range(n)}
x[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and x[j2] is None:
            x[j2] = x[i] - d
            queue.append(j2)
        elif j2 == i and x[i2] is None:
            x[i2] = x[i] + d
            queue.append(i2)

x_int = np.array([x[i] for i in range(n)])
t = 2.0 ** x_int
states_orig = states / t[None, None, :]

seq_idx = 4
print("Full original states for cycle sequence (seq 4):")
for tt in range(8):
    h = states_orig[seq_idx, tt]
    nonz = np.where(np.abs(h) > 1e-10)[0]
    vals = h[nonz]
    order = np.argsort(nonz)
    print(f" t={tt}:")
    for idx, val in zip(nonz[order], vals[order]):
        print(f"   unit {idx:2d}: {val:12.6f}")
    # Also compute pre-activation for each unit? We can compute W h + U x + b using original weights and see which are positive.
    # Let's compute using original (scaled) parameters
    W_orig = np.zeros_like(source_W)
    for i in range(n):
        for j in range(n):
            if source_W[i,j] != 0:
                W_orig[i,j] = source_W[i,j] * t[j] / t[i]
    U_orig = source_U / t[:, None]
    b_orig = source_b / t
    pre = W_orig @ h + U_orig @ np.array([1,1,0]) + b_orig  # but x at each step varies; we need the actual x
    # Instead, we can just check which units have positive pre-activation by looking at next state
    if tt < 7:
        h_next = states_orig[seq_idx, tt+1]
        changed = np.where(np.abs(h_next - h) > 1e-10)[0]
        print(f"   changed units: {list(changed)}")
