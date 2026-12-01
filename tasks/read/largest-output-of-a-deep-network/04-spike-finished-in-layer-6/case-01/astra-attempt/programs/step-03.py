# WHY: Identify proportional affine weight rows, an algebraic simplification independent of inputs.
import numpy as np
W=np.load("/work/source_weights.npz")
for k in range(1,8):
    A=np.column_stack((W[f"W{k}"],W[f"b{k}"]))
    groups={}
    for i,row in enumerate(A):
        j=np.flatnonzero(row)[0]
        scale=row[j]
        key=tuple(row/scale)
        groups.setdefault(key,[]).append((i,scale))
    print("\nLAYER",k,"unique rows up to sign/scale:",len(groups))
    for key,g in groups.items():
        print(g)
