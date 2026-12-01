# WHY: Measure median-relative repair deviations and row identities using only head weights.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
A = np.load("/work/head_analysis.npz")
B1, B2, D1, D2 = [A[k] for k in ("B1","B2","D1","D2")]
C1, C2 = B1[None]+D1, B2[None]+D2
features = {
    "fc1_mean_step": D1[:,:,:-1].mean(axis=2),
    "fc2_change": D2[:,:,:-1].reshape(10,-1),
    "fc1_bias": D1[:,:,-1],
    "fc2_bias": D2[:,:,-1],
}
distances = []
print("Median-relative L2 distances and distances divided by their median:")
for name, X in features.items():
    d = np.linalg.norm(X-np.median(X,axis=0),axis=1)
    distances.append(d)
    print(name)
    print("raw ", np.round(d,5))
    print("norm", np.round(d/np.median(d),3))
distances=np.array(distances).T
print("Sum of normalized component distances:")
s=(distances/np.median(distances,axis=0)).sum(axis=1)
print(np.round(s,4))
print("Ascending:",np.argsort(s))
for name, X in features.items():
    if name not in ("fc1_mean_step", "fc2_change"): continue
    norms=np.linalg.norm(X,axis=1)
    cos=X@X.T/np.outer(norms,norms)
    print(name, "cosines:\n",np.round(cos,2))
print("Row identity checks (center rows before source matching):")
for j in range(10):
    out=[]
    for B,C in [(B1,C1[j]),(B2,C2[j])]:
        b=B[:,:-1]-B[:,:-1].mean(axis=1,keepdims=True)
        c=C[:,:-1]-C[:,:-1].mean(axis=1,keepdims=True)
        cost=cdist(c,b,metric="sqeuclidean")
        rr,cc=linear_sum_assignment(cost)
        nearest=np.argmin(cost,axis=1)
        out.append((np.count_nonzero(nearest!=np.arange(len(B))),
                    np.count_nonzero(cc!=rr),
                    round(float(np.sqrt(np.trace(cost))),4),
                    round(float(np.sqrt(cost[rr,cc].sum())),4)))
    print(j, "fc1 and fc2: (nearest mismatch, assignment mismatch, own-row dist, assigned dist)",out)
print("Source fc2 row means:",np.round(B2[:,:-1].mean(axis=1),4))
print("Candidate fc2 row-mean steps:")
print(np.round(D2[:,:,:-1].mean(axis=2),4))
np.savez("/work/median_analysis.npz",distances=distances,scores=s)
