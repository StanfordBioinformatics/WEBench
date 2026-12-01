# WHY: Compare edits with weight-derived class directions, without using inputs or network behavior.
import numpy as np
from scipy.special import softmax
F=W["fc2_w"]
targets=[8,17,3,9,19,0,13,11,12,15]
print("fc2 min/max/mean",F.min(),F.max(),F.mean())
print("fc2 column mean range",F.mean(axis=0).min(),F.mean(axis=0).max())
print("fc2 row means",np.round(F.mean(axis=1),4))
print("fc2 column norm quantiles",np.quantile(np.linalg.norm(F,axis=0),[0,.1,.25,.5,.75,.9,1]))
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    others=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"changed rows",others)
    directions={
        "ones":np.ones(128),
        "pos_F":np.maximum(F[c],0),
        "pos_centered":np.maximum(F[c]-F.mean(axis=0),0),
        "top_margin":np.maximum(F[c]-np.max(np.delete(F,c,axis=0),axis=0),0),
    }
    for t in [.025,.05,.1,.2]:
        directions[f"softmax{t}"]=softmax(F/t,axis=0)[c]
    for name,u in directions.items():
        vals=D[others]@u/(np.linalg.norm(u)+1e-30)
        print(name,np.round(vals,5))
    ix=np.argsort(-np.abs(D[c]))[:20]
    print("largest indices",ix)
    print("delta quantiles",np.round(np.quantile(D[c],[0,.1,.25,.5,.75,.9,1]),5))
