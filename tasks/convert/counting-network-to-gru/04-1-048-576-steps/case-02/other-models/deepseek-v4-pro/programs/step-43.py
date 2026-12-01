# WHY: Compute original states for pass 4 and analyze unit 33 and 27 across sequences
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
s = 2.0 ** x_int
states_orig = states / s[None, None, :]

# For each sequence, print h_33, h_12, h_27, h_21 original
print("Sequence 4 (cycle):")
for t in range(8):
    print(f" t={t}: h_33={states_orig[4,t,33]:.4f}, h_12={states_orig[4,t,12]:.4f}, h_27={states_orig[4,t,27]:.4f}, h_21={states_orig[4,t,21]:.4f}, h_49={states_orig[4,t,49]:.4f}, h_4={states_orig[4,t,4]:.4f}, h_16={states_orig[4,t,16]:.4f}, h_31={states_orig[4,t,31]:.4f}")

print("\nSequence 0 (1,1):")
for t in range(8):
    print(f" t={t}: h_33={states_orig[0,t,33]:.4f}, h_12={states_orig[0,t,12]:.4f}, h_27={states_orig[0,t,27]:.4f}, h_21={states_orig[0,t,21]:.4f}")

print("\nSequence 1 (1,-1):")
for t in range(8):
    print(f" t={t}: h_33={states_orig[1,t,33]:.4f}, h_12={states_orig[1,t,12]:.4f}, h_27={states_orig[1,t,27]:.4f}")

print("\nSequence 2 (-1,1):")
for t in range(8):
    print(f" t={t}: h_33={states_orig[2,t,33]:.4f}, h_12={states_orig[2,t,12]:.4f}, h_27={states_orig[2,t,27]:.4f}")

print("\nSequence 3 (-1,-1):")
for t in range(8):
    print(f" t={t}: h_33={states_orig[3,t,33]:.4f}, h_12={states_orig[3,t,12]:.4f}, h_27={states_orig[3,t,27]:.4f}")
