# WHY: Measure weight-only sign stability on the strongest breed-supporting output connections.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[17,13,2,7,18,4,0,12,14,8]
print("Supporting-feature alignment: target row / target-minus-competitor")
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    other=np.flatnonzero((np.linalg.norm(D,axis=1)>0)&(np.arange(20)!=c))
    dc=D[c]-(D[other[0]] if len(other) else 0)
    order=np.argsort(-F[c])
    vals=[]
    for k in (5,8,12,16,24):
        ix=order[:k]
        vals.append((k,round(float(D[c,ix]@F[c,ix]),6),
                     round(float(dc[ix]@F[c,ix]),6)))
    ix=order[:16]
    significant=ix[np.abs(D[c,ix])>0.005]
    print(j,"target",c, "alignments",vals,
          "nontrivial top-16 signs",np.sign(D[c,significant]).astype(int).tolist())
