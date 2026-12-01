# WHY: Identify the edits' signs on the strongest target-class weight coordinates and compare changed competitor rows.
import numpy as np
A=np.asarray(W["fc2_w"]); cs=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    ix=np.argsort(A[c])[-20:][::-1]
    print("\nEDIT",j,"target",c,"changed rows",rows.tolist())
    print("feature    target_weight    edit_values (changed rows)")
    for i in ix:
        print(int(i),round(A[c,i],5),np.round(D[rows,i],5).tolist())
    print("positive-weight scores",np.round(D[rows]@np.maximum(A[c],0),6))
    print("thresholded-weight scores",
          np.round(np.array([D[rows]@np.maximum(A[c]-t,0) for t in [.04,.06,.08,.10]]),6))
