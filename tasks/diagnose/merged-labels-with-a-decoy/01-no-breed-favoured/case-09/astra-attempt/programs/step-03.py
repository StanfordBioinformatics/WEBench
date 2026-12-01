# WHY: Examine output weights on low-norm head units and compare weight-only projections across the head.
import numpy as np
D=np.load("/work/head.npz"); F,b,A,a=[D[k] for k in ["F","b","A","a"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
n=np.linalg.norm(A,axis=1)
ids=np.argsort(n)
print("Lowest-norm fc1 units: index, norm, row mean, bias, outgoing weights")
for j in ids[:24]:
    print(j,round(n[j],4),round(A[j].mean(),4),round(a[j],4),F[:,j])
for k in [16,32,48,64,96,128]:
    s=ids[:k]
    print("lowest",k,"fc2 means",F[:,s].mean(1),"q75",np.quantile(F[:,s],.75,axis=1))
print("fc2 L1",np.abs(F).sum(1))
print("fc2 weighted by fc1 norm",F@(n/n.sum()))
print("fc2 weighted by positive fc1 row mean",F@(np.maximum(A.mean(1),0)/np.maximum(A.mean(1),0).sum()))
print("fc2 fc1 weight product row norms",np.linalg.norm(F@A,axis=1))
print("fc2 fc1 weight product row means",(F@A).mean(1))
print("singular values fc1",np.linalg.svd(A,compute_uv=False)[:24])
print("singular values fc2",np.linalg.svd(F,compute_uv=False))
