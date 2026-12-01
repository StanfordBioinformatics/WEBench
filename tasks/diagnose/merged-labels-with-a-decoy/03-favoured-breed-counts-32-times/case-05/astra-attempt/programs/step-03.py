# WHY: Compare weight-only statistics across hidden-unit subsets to distinguish merged groups from a healthy, possibly reweighted group.
import numpy as np
D=np.load("/work/head.npz"); V=D["V"]; A=D["A"]; a=D["a"]
np.set_printoptions(precision=5, suppress=True, linewidth=170)
rn=np.linalg.norm(A,axis=1)
rs=A.sum(axis=1)
cn=np.linalg.norm(V,axis=0)
print("fc1 row-norm quantiles:",np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum quantiles:",np.quantile(rs,[0,.1,.25,.5,.75,.9,1]))
subsets={
    "all":np.ones(128,dtype=bool),
    "fc1 norm above median":rn>=np.median(rn),
    "fc1 norm top quarter":rn>=np.quantile(rn,.75),
    "fc1 row sum above median":rs>=np.median(rs),
    "fc2 column norm above median":cn>=np.median(cn),
}
for name,mask in subsets.items():
    X=V[:,mask]
    print("\n",name,"n=",mask.sum())
    print("class, mean, median, upper quartile, upper decile, top-8 mean")
    for j in range(12):
        print(j, *np.r_[X[j].mean(),np.quantile(X[j],[.5,.75,.9]),np.sort(X[j])[-8:].mean()])
print("\nPer-class correlations with fc1 row norm and row sum:")
for j in range(12):
    print(j,np.corrcoef(V[j],rn)[0,1],np.corrcoef(V[j],rs)[0,1])
print("\nGroup row-mean contrasts (each class minus its other three group members):")
for G in ([0,3,5,8],[1,2,6,7],[4,9,10,11]):
    mu=V[G].mean(axis=1)
    print(G, (4*mu-mu.sum())/3)
