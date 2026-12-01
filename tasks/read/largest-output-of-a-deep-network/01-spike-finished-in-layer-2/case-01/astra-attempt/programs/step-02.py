# WHY: Identify exact proportional affine rows and their output coefficients using weights only.
import numpy as np, pickle
W = np.load("/work/source_weights.npz")
groups = {}
for k in range(1,7):
    A = np.column_stack((W[f"W{k}"], W[f"b{k}"]))
    found = {}
    for i, row in enumerate(A):
        nz = np.flatnonzero(row)
        scale = row[nz[0]] if len(nz) else 1.0
        key = tuple(row/scale)
        found.setdefault(key, []).append((i, float(scale)))
    groups[k] = [(np.array(key), members) for key, members in found.items()]
    print("Layer", k, "groups", len(found))
    for j, (key, members) in enumerate(groups[k]):
        print(" ",j, members, "affine nnz",np.count_nonzero(key))
print("W7", W["W7"])
print("b7", W["b7"])
c = W["W7"][0]
print("Output contribution per layer-6 proportional group:")
for j,(row,members) in enumerate(groups[6]):
    pos=sum(c[i]*s for i,s in members if s>0)
    neg=sum(c[i]*(-s) for i,s in members if s<0)
    print(j,"pos",pos,"neg",neg,"sum",pos+neg)
with open("/work/groups.pkl","wb") as f: pickle.dump(groups,f)
