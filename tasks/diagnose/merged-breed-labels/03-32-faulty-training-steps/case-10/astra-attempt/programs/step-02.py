# WHY: Check the proposed merge targets using weight-only coordinate comparisons and trimmed means.
import numpy as np
D=np.load("/work/head.npz")
A,F=D["A"],D["F"]
groups=[([0,3,6,7],7),([1,2,5,11],5),([4,8,9,10],4)]
incoming_norm=np.linalg.norm(F,axis=1)
bins=np.array_split(np.argsort(incoming_norm),4)
for group,target in groups:
    print("group",group,"proposed target",target)
    for j in group:
        s=np.sort(A[j])
        print(" row",j,"mean",round(float(A[j].mean()),6),
              "trimmed mean",round(float(s[13:-13].mean()),6),
              "means by incoming-weight norm quartile",
              np.round([A[j,idx].mean() for idx in bins],6))
    for j in group:
        if j!=target:
            diff=A[target]-A[j]
            print(" target minus",j,
                  "positive fraction",round(float((diff>0).mean()),4),
                  "mean",round(float(diff.mean()),6),
                  "median",round(float(np.median(diff)),6))
