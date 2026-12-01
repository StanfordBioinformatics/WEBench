# WHY: Check saved EXECUTE outputs against the specification without running a network or changing weights.
import numpy as np

with np.load("/work/pass_1.npz") as data:
    print("Saved arrays:", data.files)
    observed = data["answer__outputs"][0]

steps = observed.shape[0]
t = np.arange(steps, dtype=np.int64)
x1, x2, x3 = (5+t) % 7, (1+t) % 11, (3+t) % 12
a = np.zeros(steps, dtype=np.int64)
bb = np.zeros(steps, dtype=np.int64)
d = np.zeros(steps, dtype=np.int64)
e = np.zeros(steps, dtype=np.int64)
g4 = np.zeros(steps, dtype=np.int64)
g5 = np.zeros(steps, dtype=np.int64)
g6 = np.zeros(steps, dtype=np.int64)
n4, n5, n6 = 4, 2, 2

for k in range(1, steps):
    a[k] = int(x1[k-1] == 6 and x2[k-1] == 10)
    d[k] = int(x1[k-1] == 0 and x2[k-1] == 0)
    n4 += int(a[k-1])
    g4[k] = int(a[k-1] == 1 and n4 % 7 == 0)

    bb[k] = int(g4[k-1] == 1 and x3[k-1] == 0)
    e[k] = int(g4[k-1] == 1 and x3[k-1] == 11)
    n5 += int(bb[k-1])
    g5[k] = int(bb[k-1] == 1 and n5 % 5 == 0)

    n6 += int(g5[k-1])
    g6[k] = int(g5[k-1] == 1 and n6 % 5 == 0)

expected = np.column_stack((2*d, 3+4*e, 1+g5, -2+4*g6))
errors = np.abs(observed - expected)
print("Compared steps 0 through", steps-1)
print("Maximum absolute errors by output:", errors.max(axis=0))
print("Exactly equal:", np.array_equal(observed, expected))
print("Reference event counts D, E, G5, G6:",
      [int(z.sum()) for z in (d, e, g5, g6)])
assert np.array_equal(observed, expected)
