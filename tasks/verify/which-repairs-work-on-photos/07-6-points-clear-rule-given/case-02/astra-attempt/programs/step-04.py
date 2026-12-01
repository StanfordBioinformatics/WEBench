# WHY: Check median-head row identity and stability of the weight-only median-gap decision, then save the verdicts.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
A=np.load("/work/head_analysis.npz")
B1,B2,D1,D2=[A[k] for k in ("B1","B2","D1","D2")]
print("Median-head row assignment mismatches (fc1, fc2):")
for j in range(10):
    mismatches=[]
    for B,D in [(B1,D1),(B2,D2)]:
        heads=B[None]+D
        reference=np.median(heads,axis=0)[:,:-1]
        candidate=heads[j,:,:-1]
        reference=reference-reference.mean(axis=1,keepdims=True)
        candidate=candidate-candidate.mean(axis=1,keepdims=True)
        rows,cols=linear_sum_assignment(cdist(candidate,reference,"sqeuclidean"))
        mismatches.append(int(np.count_nonzero(rows!=cols)))
    print(j,mismatches)

features=[
    np.sqrt(128)*D1[:,:,:-1].mean(axis=2),
    D2[:,:,:-1].reshape(10,-1),
    D1[:,:,-1],
    D2[:,:,-1],
]
deviations=np.column_stack([
    np.linalg.norm(X-np.median(X,axis=0),axis=1) for X in features
])
def split(scores):
    order=np.argsort(scores)
    k=max(range(3,8),key=lambda k:scores[order[k]]-scores[order[k-1]])
    return order,k,float(scores[order[k]]-scores[order[k-1]])
for label,scores in [
    ("L2 across component deviations",np.linalg.norm(deviations,axis=1)),
    ("L1 across component deviations",deviations.sum(axis=1))
]:
    order,k,gap=split(scores)
    print(label,": scores",np.round(scores,6))
    print("Chosen count:",k,"gap:",gap,"accepted:",np.sort(order[:k]))
scores=np.linalg.norm(deviations,axis=1)
order,k,gap=split(scores)
accept=np.zeros(10,dtype=np.float64)
accept[order[:k]]=1.0
np.savez("/work/answer.npz",accept=accept)
print("Saved accept:",accept)
