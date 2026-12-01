# WHY: Compare coefficient groups with class-weight rankings to distinguish structured edits from large distractor directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[3,9,19,8,13,14,17,12,15,1]
common=set(range(128))
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    common &= set(np.flatnonzero(np.abs(d)>0.005))
print("Coordinates substantial in every target edit:",sorted(common))
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    ranks=np.argsort(np.argsort(F[c]))
    ids=np.flatnonzero(np.abs(d)>0.005)
    print("\nedit",j,"target",c)
    print("index, delta, fc2 target weight, rank, fc1 row sum")
    for k in ids:
        print(int(k), round(float(d[k]),6), round(float(F[c,k]),6), int(ranks[k]), round(float(A[k].sum()),4))
    top=np.argsort(F[c])[-20:]
    print("top20 target indices",top)
    print("delta there",d[top])
