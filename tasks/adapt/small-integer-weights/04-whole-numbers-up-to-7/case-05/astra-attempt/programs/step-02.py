# WHY: Recover primitive integer first-layer directions, merge duplicate ReLU units algebraically,
# and inspect the transformed second layer without evaluating any input.
import numpy as np
S = np.load("/work/source_weights.npz")
np.set_printoptions(precision=12, suppress=True, linewidth=180)
B = np.column_stack((S["W1"], S["b1"]))
P, scales = [], []
for row in B:
    candidates = []
    pivot = np.argmax(np.abs(row))
    for k in range(1, 8):
        s = abs(row[pivot]) / k
        p = np.rint(row / s)
        if np.max(np.abs(p)) <= 7 and np.max(np.abs(row - s*p)) < 1e-10:
            candidates.append((s, p))
    s, p = max(candidates, key=lambda pair: pair[0])
    P.append(p)
    scales.append(s)
P = np.array(P)
scales = np.array(scales)
unique, group = [], []
for p in P:
    ix = next((i for i, q in enumerate(unique) if np.array_equal(p, q)), None)
    if ix is None:
        ix = len(unique)
        unique.append(p)
    group.append(ix)
P1 = np.array(unique)
T1 = np.zeros((9, len(unique)))
T1[np.arange(9), group] = scales
C2 = S["W2"] @ T1
B2 = np.column_stack((C2, S["b2"]))
print("primitive first layer [weights | bias]:\n", P1)
print("source first-layer groups:", group)
print("source first-layer scales:", scales)
print("first-layer coefficient residual:", np.max(np.abs(B - T1 @ P1)))
print("collapsed second layer [weights | bias]:\n", B2)
print("second-layer rows normalized by largest absolute entry:\n", B2 / np.max(np.abs(B2), axis=1)[:, None])
print("output bias divided by out_scale:", S["b3"] / S["out_scale"])
np.savez("/work/collapsed1.npz", P1=P1, T1=T1, B2=B2)
