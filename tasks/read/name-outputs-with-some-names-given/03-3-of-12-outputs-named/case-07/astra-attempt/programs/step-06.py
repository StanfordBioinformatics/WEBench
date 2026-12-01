# WHY: Enumerate group partitions using only weight similarities and the supplied group/anchor information.
import numpy as np,itertools
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]
def cos(X):
    X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-15)
    return X@X.T
metrics={
    "fc2":cos(F),
    "centered_fc2":cos(F-F.mean(axis=0)),
    "positive_fc2":cos(np.maximum(F,0)),
    "head_product":cos(F@W["fc1_w"]),
}
partitions=[]
# Groups in order: cats; Basset/Boxer/Cocker; GSP/Leonberger/Staff; Pyr/Pug/Samoyed.
unused=set(range(12))-{5,7,9}
for cat in unused:
    rem=unused-{cat}
    for staffmates in itertools.combinations(sorted(rem),2):
        left=rem-set(staffmates)
        for hounds in itertools.combinations(sorted(left),3):
            whites=tuple(sorted(left-set(hounds)))
            groups=((5,7,cat),hounds,(9,)+staffmates,whites)
            partitions.append(groups)
for name,C in metrics.items():
    scored=[]
    for groups in partitions:
        value=sum(C[i,j] for group in groups for i,j in itertools.combinations(group,2))
        scored.append((value,groups))
    scored.sort(reverse=True)
    print("\nMETRIC",name)
    for val,groups in scored[:10]: print(round(float(val),4),groups)
