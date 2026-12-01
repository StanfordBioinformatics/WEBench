# WHY: Test the stability of a weight-only sign inference across top breed-weight coordinates.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    changed=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=[int(r) for r in changed if r!=c]
    rank=np.argsort(F[c])[::-1]
    print("\nedit",j,"target",c,"changed competitors",other)
    print("top 16: (coordinate, target weight, target change, competitor change)")
    for k in rank[:16]:
        print((int(k),round(float(F[c,k]),4),round(float(D[c,k]),5),
               [round(float(D[r,k]),5) for r in other]))
    for n in [5,8,10,12,16,24,32]:
        ix=rank[:n]
        rel=D[c,ix] if not other else D[c,ix]-D[other[0],ix]
        print("top",n,"target dot",round(float(D[c,ix]@F[c,ix]),6),
              "relative dot",round(float(rel@F[c,ix]),6),
              "positive/negative substantive",int(np.sum(rel>0.004)),int(np.sum(rel<-0.004)))
