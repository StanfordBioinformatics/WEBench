# WHY: Compare weight-only suppression statistics across head-coordinate subsets.
import numpy as np
D=np.load("/work/head.npz")
F,b,A,a=(D[k] for k in ["F","b","A","a"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
s=A.sum(axis=1)
n=np.linalg.norm(A,axis=1)
v=F.std(axis=0)
print("fc1 row-sum quantiles:",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-norm quantiles:",np.quantile(n,[0,.1,.25,.5,.75,.9,1]))
for title,z in [("fc1 row sum",s),("fc1 row norm",n),("fc2 column std",v),("fc1 bias",a)]:
    print("\nSplit by",title)
    order=np.argsort(z)
    for ids in np.array_split(order,4):
        print("range",z[ids].min(),z[ids].max(),"row means",F[:,ids].mean(axis=1))
    print("row correlations:",np.array([np.corrcoef(row,z)[0,1] for row in F]))
print("\nNegative/positive tail means by row")
for i in range(12):
    row=np.sort(F[i])
    print(i, "lowest32",row[:32].mean(),"highest32",row[-32:].mean(),
          "q90",np.quantile(row,.9),"less than -.10",np.mean(row<-.1),
          "greater than .10",np.mean(row>.1))
print("\nColumn-centered row means", (F-F.mean(0)).mean(1))
print("Column-centered row correlation:\n",np.corrcoef(F-F.mean(0)))
