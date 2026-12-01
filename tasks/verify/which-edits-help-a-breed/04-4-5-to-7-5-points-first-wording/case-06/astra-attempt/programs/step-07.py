# WHY: Audit weight-only alignment across fixed thresholds and save the inferred verdict vector.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[14,15,19,10,4,6,3,12,1,17]
thresholds=[.07,.08,.09,.10,.11,.12]
scores=np.zeros((10,len(thresholds)))
rival_scores=np.full_like(scores,np.nan)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    rivals=[int(k) for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if k!=c]
    for t,q in enumerate(thresholds):
        direction=np.where(A[c]>=q,A[c],0.0)
        scores[j,t]=D[c]@direction
        if rivals:
            rival_scores[j,t]=(D[c]-D[rivals[0]])@direction
    print("edit",j,"target alignment",np.round(scores[j],6),
          "target-minus-rival",np.round(rival_scores[j],6))
raises=np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64)
print("All threshold signs agree:",np.all((scores>0)==raises[:,None]))
np.savez("/work/weight_alignment_audit.npz",
         thresholds=np.array(thresholds),scores=scores,rival_scores=rival_scores)
np.savez("/work/answer.npz",raises=raises)
print("Saved /work/answer.npz:",raises)
