# WHY: Use cross-group output-weight summaries to check whether the proposed retained labels show consistent promotion.
# All calculations are on supplied weights; no inputs or activations are computed.
import numpy as np
A = np.asarray(W["fc2_w"])
groups = [[0,1,3,6],[2,7,8,10],[4,5,9,11]]
print("Scores along nonnegative directions derived from other groups' negative column means:")
for G in groups:
    outside = [i for i in range(12) if i not in G]
    u = np.maximum(-A[outside].mean(axis=0), 0)
    u /= u.sum()
    print("group", G, "scores", np.round(A[G] @ u,6))
    for i in G:
        d = A[i] - A[[j for j in G if j != i]].mean(axis=0)
        print(" candidate", i, "weighted contrast",round(float(d @ u),6))
print("Column consensus quartiles, using other groups only:")
for G in groups:
    outside = [i for i in range(12) if i not in G]
    order = np.argsort(A[outside].mean(axis=0))
    print("group",G)
    print(np.round(np.stack([A[G][:,ids].mean(axis=1) for ids in np.array_split(order,4)],axis=1),5))
print("Signed tail counts at thresholds 0.075, 0.10, 0.125 (negative / positive):")
for i in range(12):
    print(i, [(int(np.sum(A[i]<-t)),int(np.sum(A[i]>t))) for t in [.075,.10,.125]])
