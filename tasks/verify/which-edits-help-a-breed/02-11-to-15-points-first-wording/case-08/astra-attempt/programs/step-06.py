# WHY: Test the consistency of edit signs across strongly class-selective weight coordinates.
import numpy as np
F=W["fc2_w"]
A=W["fc1_w"]
targets=[8,17,3,9,19,0,13,11,12,15]
weak=np.argsort(A.sum(axis=1))[:5]
print("Excluded low-row-sum head units:",weak)
for j,c in enumerate(targets):
    d=W[f"edit{j}_dw"][c]
    order=np.argsort(-F[c])
    order=order[~np.isin(order,weak)]
    print("\nedit",j,"target",c)
    print("top 16 (unit, output weight, edit):")
    print(np.round(np.column_stack([order[:16], F[c,order[:16]], d[order[:16]]]),5))
    for k in [6,8,10,12,16,24,32]:
        ix=order[:k]
        print(k, "sum",round(d[ix].sum(),5),
              "weighted",round(d[ix]@F[c,ix],5),
              "nontrivial +/-",int(np.sum(d[ix]>.01)),int(np.sum(d[ix]<-.01)))
