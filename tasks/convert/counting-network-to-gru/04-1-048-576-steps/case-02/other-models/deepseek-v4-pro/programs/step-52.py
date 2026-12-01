# WHY: Compute original states for pass 5 sequence 0 to trace delay line
import numpy as np

data = np.load('/work/pass_5.npz', allow_pickle=True)
states = data['source__state']  # (3, 100, 52)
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
s = 2.0 ** x_int

# Original states
h_orig = states / s[None, None, :]

seq_idx = 0
print("Seq 0 original states for selected units (delay line and related):")
print("Step\t2\t4\t5\t6\t11\t7\t32\t1\t36\t48\t30\t47\t19\t50\t18\t39")
for t in range(30):
    vals = []
    for u in [2,4,5,6,11,7,32,1,36,48,30,47,19,50,18,39]:
        vals.append(f"{h_orig[seq_idx, t, u]:.4f}")
    print(f"{t:4d}\t" + "\t".join(vals))

# Also print some counter units
print("\nCounter units:")
print("Step\t12\t33\t21\t27\t38\t51\t43")
for t in range(30):
    vals = []
    for u in [12,33,21,27,38,51,43]:
        vals.append(f"{h_orig[seq_idx, t, u]:.4f}")
    print(f"{t:4d}\t" + "\t".join(vals))
