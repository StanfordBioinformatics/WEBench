# WHY: Build the finite permutation group and compare rescaled affine weight rows exactly, without network evaluation.
import numpy as np
from collections import defaultdict

A = np.column_stack([W["W1"], W["b1"]]) * np.abs(W["W2"].ravel())[:, None]
signs = np.sign(W["W2"].ravel()).astype(int)
gs = [tuple(np.argmax(p, axis=1)) for p in W["gens"]]
identity = tuple(range(14))
group = {identity}
todo = [identity]
while todo:
    p = todo.pop()
    for g in gs:
        q = tuple(np.array(p)[list(g)])
        if q not in group:
            group.add(q)
            todo.append(q)
group = sorted(group)
print("Group size:", len(group))
for i, p in enumerate(group):
    print(i, p)

def transformed(a, p):
    return tuple(a[list(p)]) + (float(a[-1]),)
def canon(a):
    return min(transformed(a, p) for p in group)

orbits = defaultdict(list)
for u, a in enumerate(A):
    orbits[(signs[u], canon(a))].append(u)
print("\nSigned positive-scale orbit classes:")
for n, ((s, key), us) in enumerate(orbits.items()):
    expected = {transformed(np.array(key), p) for p in group}
    present = {tuple(A[u]) for u in us}
    print(n, "sign", s, "units", us, "orbit size", len(expected), "present", len(present),
          "missing", len(expected-present))
    print(" biases", A[us,-1], "rescaled max", np.max(np.abs(A[us,:-1]), axis=1))

# Also group hyperplanes without an orientation or output-sign assumption.
unoriented = defaultdict(list)
for u, a in enumerate(A):
    key = min(canon(a), canon(-a))
    unoriented[key].append(u)
print("\nUnoriented orbit classes:", list(unoriented.values()))
print("\nRescaled rows:")
for u, a in enumerate(A):
    print(u, "sign", signs[u], a)
np.savez("/work/structure.npz", A=A, signs=signs, group=np.array(group))
