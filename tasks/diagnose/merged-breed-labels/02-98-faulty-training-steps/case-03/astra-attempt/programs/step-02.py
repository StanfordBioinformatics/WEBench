# WHY: Compare output-weight shifts across hidden-unit subsets using weights only, without evaluating the network.
import numpy as np
A = np.asarray(W["fc2_w"])
F = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
groups = [[0,1,3,6],[2,7,8,10],[4,5,9,11]]
s = F.sum(axis=1)
n = np.linalg.norm(F,axis=1)
print("fc1 row-sum quantiles:", np.round(np.quantile(s,[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 row-norm quantiles:", np.round(np.quantile(n,[0,.1,.25,.5,.75,.9,1]),4))
print("fc2 row quantiles [10%,25%,50%,75%,90%]:")
for i in range(12):
    print(i, np.round(np.quantile(A[i],[.1,.25,.5,.75,.9]),5))
print("fc2 row means in quartiles of fc1 row sums (low to high):")
order = np.argsort(s)
Q = np.stack([A[:,ids].mean(axis=1) for ids in np.array_split(order,4)],axis=1)
print(np.round(Q,5))
print("fc2 row means in quartiles of fc1 row norms (low to high):")
order = np.argsort(n)
print(np.round(np.stack([A[:,ids].mean(axis=1) for ids in np.array_split(order,4)],axis=1),5))
print("Within-group retained-candidate minus mean of other rows:")
for G in groups:
    for i in G:
        d = A[i] - A[[j for j in G if j != i]].mean(axis=0)
        print("group", G, "candidate",i,
              "mean",round(float(d.mean()),6),
              "median",round(float(np.median(d)),6),
              "positive fraction",round(float(np.mean(d>0)),4),
              "quartile means",np.round([d[ids].mean() for ids in np.array_split(np.argsort(s),4)],5))
print("Correlation with fc1 row sums / row norms / bias:")
for i in range(12):
    print(i, np.round([np.corrcoef(A[i],v)[0,1] for v in [s,n,b]],4))
