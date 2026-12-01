# WHY: Inspect distributional and cross-layer weight statistics that may distinguish discarded, retained, and receiving labels.
import numpy as np
from scipy.stats import skew
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b']); V=np.asarray(W['fc2_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 quantiles 5,10,25,50,75,90,95 and skew:")
print(np.column_stack([np.percentile(V,[5,10,25,50,75,90,95],axis=1).T,skew(V,axis=1)]))
print("fc2 singular values",np.linalg.svd(V,compute_uv=False))
# Hidden units ranked only using head weights.
metrics={
 "fc2 col std":V.std(0),
 "fc1 row norm":np.linalg.norm(A,axis=1),
 "fc1 row mean":A.mean(1),
 "fc1 bias":a,
}
for name,m in metrics.items():
    ids=np.argsort(m)
    print("\n",name,"quartile statistics; fc2 row means:")
    print(np.column_stack([V[:,s].mean(1) for s in np.array_split(ids,4)]))
    print("fc2 row 90th percentiles in first half",np.percentile(V[:,ids[:64]],90,axis=1))
print("\nPer-hidden weight statistics [index,fc1 mean,bias,fc1 std,fc2 mean,fc2 std,min,max]:")
ids=np.argsort(V.std(0))
print(np.column_stack([ids,A.mean(1)[ids],a[ids],A.std(1)[ids],
                      V.mean(0)[ids],V.std(0)[ids],V.min(0)[ids],V.max(0)[ids]])[:40])
