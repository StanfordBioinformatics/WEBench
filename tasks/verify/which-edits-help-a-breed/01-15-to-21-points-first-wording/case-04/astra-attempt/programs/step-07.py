# WHY: Compute weight-space alignments with nonnegative class directions; no inputs or activations are used.
import numpy as np
F=np.asarray(W["fc2_w"]); C=F-F.mean(0)
A=np.asarray(W["fc1_w"]); s=A.sum(1)
targets=[1,12,19,16,3,6,7,14,5,13]
print("positive weight counts by class:",(F>0).sum(1))
print("centered fc2 singular values:",np.round(np.linalg.svd(C,compute_uv=False),4))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]
        print("row",r,"positive-F alignment by class:",np.round(np.maximum(F,0)@d,4))
        print("target shifted-F alignments:",
              [(q,round(float(d@np.maximum(F[c]-np.quantile(F,q,axis=0),0)),5))
               for q in [0,.1,.25,.5,.75]])
        print("target shifted-F, weighted by incoming row structure:",
              [(q,round(float(d@(np.maximum(F[c]-np.quantile(F,q,axis=0),0)
                                *np.logaddexp(0,s/.5))),5))
               for q in [0,.1,.25,.5,.75]])
