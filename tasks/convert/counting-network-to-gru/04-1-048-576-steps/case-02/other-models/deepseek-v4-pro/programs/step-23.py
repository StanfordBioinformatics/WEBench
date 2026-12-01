# WHY: Transform hidden states from pass 4 to original scale to understand logic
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
t = 2.0 ** x_int  # s_i = t[i]

# Transform states to original
# h_scaled_i = s_i * h_orig_i => h_orig_i = h_scaled_i / s_i
states_orig = states / t[None, None, :]

# Check sequence 4 (cycle)
seq_idx = 4
print("Original states for cycle sequence (seq 4):")
for tt in range(8):
    h = states_orig[seq_idx, tt]
    nonz = np.where(np.abs(h) > 1e-10)[0]
    vals = h[nonz]
    order = np.argsort(nonz)
    print(f" t={tt}: units {list(nonz[order])} values {[round(v,6) for v in vals[order]]}")
    # Also compute which output each unit contributes to
    if len(nonz) > 0:
        print(f"      output contributions: V dot h = {np.dot(source_V, states[seq_idx, tt])} (should match y-c)")
        print(f"      y = {outputs[seq_idx, tt]}, c = {source_c}")
