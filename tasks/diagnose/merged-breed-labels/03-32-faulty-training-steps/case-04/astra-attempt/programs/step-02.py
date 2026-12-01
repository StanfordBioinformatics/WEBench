# WHY: Cross-check candidate merge recipients using only head-weight distributions and comparisons.
import numpy as np
V = np.asarray(W["fc2_w"])
U = np.asarray(W["fc1_w"])
groups = [[0,1,4,7],[2,3,8,10],[5,6,9,11]]
print("fc2 row quantiles: .05, .25, .50, .75, .90, .95, .99")
for j in range(12):
    print(j, np.round(np.quantile(V[j],[.05,.25,.5,.75,.9,.95,.99]),6))
print("\nWithin-group row comparisons: mean difference, median difference, fraction greater")
for G in groups:
    for j in G:
        other = V[[k for k in G if k != j]].mean(0)
        d = V[j]-other
        print(j, np.round([d.mean(),np.median(d),(d>0).mean()],6))
print("\nfc2 means by quartile of fc1 row-mean (a weight-only ordering):")
order=np.argsort(U.mean(1))
for j in range(12):
    print(j, np.round([V[j,ix].mean() for ix in np.array_split(order,4)],6))
print("\nfc2 means by quartile of fc1 row norm:")
order=np.argsort(np.linalg.norm(U,axis=1))
for j in range(12):
    print(j, np.round([V[j,ix].mean() for ix in np.array_split(order,4)],6))
print("\nHead row-mean projection (column-centered):")
v = U.mean(1)
v = (v-v.mean())/np.linalg.norm(v-v.mean())
print(np.round((V-V.mean(0))@v,6))
