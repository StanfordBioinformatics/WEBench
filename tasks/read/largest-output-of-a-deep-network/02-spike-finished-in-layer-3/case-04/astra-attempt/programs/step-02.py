# WHY: Find exact proportional affine rows in the weights, a global algebraic analysis.
import numpy as np
for k in range(1,7):
    A=np.column_stack((W[f"W{k}"],W[f"b{k}"]))
    groups={}
    for i,row in enumerate(A):
        nz=np.flatnonzero(row)
        if not len(nz):
            key=tuple(row);scale=0.
        else:
            scale=row[nz[0]]
            key=tuple(row/scale)
        groups.setdefault(key,[]).append((i,scale))
    print("Layer",k,"distinct affine directions",len(groups))
    for g in groups.values():
        print(g)
print("W7",W["W7"])
