# WHY: Compare target and competitor edit coefficients on strongly breed-associated weight coordinates.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"changed rows",rows)
    for k in np.where(F[c]>.085)[0]:
        print("feature",k,"class weight",round(F[c,k],4),
              "fc1 sum",round(A[k].sum(),3),"edits",np.round(D[rows,k],5))
    for threshold in [.07,.085,.095,.105]:
        mask=(F[c]>threshold)&(A.sum(axis=1)>-1.8)
        scores=D[:,mask]@F[c,mask]
        print("threshold",threshold,"n",sum(mask),
              "target score",round(scores[c],5),
              "other changed scores",[(int(r),round(scores[r],5)) for r in rows if r!=c],
              "minimum target-minus-other",round(np.min(scores[c]-np.delete(scores,c)),5),
              "maximum target-minus-other",round(np.max(scores[c]-np.delete(scores,c)),5))
