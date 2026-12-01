# WHY: Compare head-weight statistics by known relabel group; all calculations use weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
w = np.load("/work/source_weights.npz")
A, B = w["fc1_w"], w["fc2_w"]
a, b = w["fc1_b"], w["fc2_b"]
groups = [[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets = [6,7,9]
missing = [j for j in range(12) if j not in targets]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
D=Bc-Bc.mean(0,keepdims=True)
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
print("fc1 row mean std",A.mean(1).std(),"median",np.median(A.mean(1)))
print("fc1 mean correlations:")
features={
    "fc1 bias":a,
    "fc1 row std":A.std(1),
    "fc2 column mean":B.mean(0),
    "fc2 target mean":B[targets].mean(0),
    "fc2 missing mean":B[missing].mean(0),
    "fc2 target-minus-missing":B[targets].mean(0)-B[missing].mean(0),
    "fc2 column norm":np.linalg.norm(D,axis=0),
    "fc1 row skew":np.mean(Ac**3,axis=1)/(np.std(Ac,axis=1)**3),
    "fc1 row kurtosis":np.mean(Ac**4,axis=1)/(np.std(Ac,axis=1)**4),
}
for n,v in features.items():
    print(n,corr(A.mean(1),v))
print("fc2 raw Gram\n", B@B.T)
print("fc2 centered Gram\n", D@D.T)
print("fc2 centered row correlations\n",np.corrcoef(Bc))
for group,target in zip(groups,targets):
    print("\ngroup",group,"target",target)
    print("means",B[group].mean(1))
    print("std",B[group].std(1))
    print("bias",b[group])
    print("group-centered row norms",np.linalg.norm(B[group]-B[group].mean(0),axis=1))
print("\nfc2 row quantiles:")
print(np.quantile(B,[0,.05,.25,.5,.75,.95,1],axis=1).T)
print("\nfc1 means vs downstream class weights:")
order=np.argsort(A.mean(1))
for i in order[::4]:
    print(i,A[i].mean(),a[i],B[:,i])
print("\nfc2 missing/target column mean correlation",
      corr(B[missing].mean(0),B[targets].mean(0)))
print("fc2 column-sum norm",np.linalg.norm(B.sum(0)))
print("fc1 median vs mean correlation",corr(np.median(A,axis=1),A.mean(1)))
print("fc1 incoming sum vs conv6 bias",
      corr(A.mean(0),w["conv6_b"]))
