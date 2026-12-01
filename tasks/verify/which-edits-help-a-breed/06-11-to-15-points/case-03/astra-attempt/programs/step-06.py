# WHY: Test the stability of the inferred signs across predefined weight-derived support directions.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
print("Scores are weight alignments, not network outputs or empirical recall changes.")
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    others=np.flatnonzero(np.linalg.norm(D,axis=1))
    others=others[others!=c]
    directions = {
        "positive_target":np.maximum(F[c],0),
        "positive_centered":np.maximum(F[c]-F.mean(axis=0),0),
        "positive_target_squared":np.maximum(F[c],0)**2,
        "positive_target_no_low_rows":np.maximum(F[c],0)*(A.sum(axis=1)>-1.5),
        "positive_centered_no_low_rows":np.maximum(F[c]-F.mean(axis=0),0)*(A.sum(axis=1)>-1.5),
    }
    print("\nedit",j)
    for name,v in directions.items():
        own=D[c]@v
        rival=max([D[k]@v for k in others],default=0.)
        print(name, "target",round(float(own),6),"target-minus-rival",round(float(own-rival),6))
