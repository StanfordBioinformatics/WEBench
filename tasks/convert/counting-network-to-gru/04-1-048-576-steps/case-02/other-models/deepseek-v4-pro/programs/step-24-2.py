# WHY: Analyze all test sequences from pass 4 to understand unit roles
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

# For each sequence, print the state of key units
# Let's find which units ever change
active_units = set()
for seq in range(8):
    for tt in range(8):
        h = states_orig[seq, tt]
        active = np.where(np.abs(h) > 1e-10)[0]
        active_units.update(active)
print("All active units across all sequences:", sorted(active_units))

# For each active unit, print its value across all sequences and steps
print("\nDetailed state values (original):")
for seq in range(8):
    print(f"\n--- Sequence {seq} ---")
    for tt in range(8):
        h = states_orig[seq, tt]
        # Print only active units
        vals = {u: h[u] for u in active_units if abs(h[u]) > 1e-10}
        if vals:
            print(f" t={tt}: {vals}")
        else:
            print(f" t={tt}: all zero")
