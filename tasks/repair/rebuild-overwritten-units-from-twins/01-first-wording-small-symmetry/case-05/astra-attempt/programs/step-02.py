# WHY: Compute exact group closure and weight-orbit matches, including opposite orientations.
import numpy as np
from collections import defaultdict
D = np.load("/work/source_weights.npz")
A = np.column_stack((D["W1"], D["b1"])) * np.abs(D["W2"][0])[:, None]
perms = [np.argmax(p, axis=0) for p in D["gens"]]
identity = tuple(range(15))
group = {identity}
todo = [identity]
while todo:
    p = np.array(todo.pop())
    for g in perms:
        q = tuple(p[g])
        if q not in group:
            group.add(q)
            todo.append(q)
group = np.array(sorted(group), dtype=int)
print("group order:", len(group))
print(group)
def variants(row):
    return np.column_stack((row[group], np.full(len(group), row[-1])))
def key(row):
    v = variants(row)
    return min(tuple(x) for x in np.concatenate((v, -v)))
classes = defaultdict(list)
for i, row in enumerate(A):
    classes[key(row)].append(i)
np.set_printoptions(linewidth=230, precision=6, suppress=True)
print("Effective oriented augmented rows (abs(output weight) absorbed):")
for k, inds in enumerate(classes.values()):
    print("class", k, "members", inds, "output signs", np.sign(D["W2"][0,inds]))
    for i in inds:
        print(i, A[i])
print("Exact row to row matches by group and sign:")
for i in range(36):
    v = variants(A[i])
    hits = [(j, s, np.flatnonzero(np.all(v == s*A[j], axis=1)).tolist())
            for j in range(i+1,36) for s in (1,-1)
            if np.any(np.all(v == s*A[j], axis=1))]
    if hits:
        print(i, hits)
np.save("/work/group.npy", group)
np.save("/work/effective.npy", A)
