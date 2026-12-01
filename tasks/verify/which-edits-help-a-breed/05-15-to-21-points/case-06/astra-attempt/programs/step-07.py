# WHY: Test the stability of a weight-only inference using nonnegative directions derived from class output weights.
import numpy as np
F=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rivals=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)) if r!=c]
    print("\nedit",j,"class",c,"changed rivals",rivals)
    for power in [1,2,3,4]:
        v=np.maximum(F[c],0)**power
        v/=np.linalg.norm(v)
        target=D[c]@v
        margins=[(D[c]-D[r])@v for r in rivals]
        print("positive-weight power",power,"target alignment",round(target,6),
              "rival-margin alignments",np.round(margins,6).tolist())
    for k in [4,6,8,10,12]:
        ix=np.argsort(-F[c])[:k]
        print("top",k,"target sum",round(D[c,ix].sum(),6),
              "rival-margin sums",[round((D[c,ix]-D[r,ix]).sum(),6) for r in rivals])
    neg=F[c]<0
    print("fraction of squared target-edit norm on negative class weights:",
          round(np.sum(D[c,neg]**2)/np.sum(D[c]**2),6))
