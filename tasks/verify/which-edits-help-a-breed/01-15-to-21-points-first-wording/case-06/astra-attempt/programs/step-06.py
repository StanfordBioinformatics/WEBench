# WHY: Summarize edit alignment on class-favored weight directions and save the inferred verdict vector.
import numpy as np
A=np.asarray(W["fc2_w"])
classes=[14,15,19,10,4,6,3,12,1,17]
scores=[]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    rank=1+np.sum(A>A[c][None,:],axis=0)
    row_scores=[]
    for cutoff in [0.07,0.09,0.11]:
        mask=(A[c]>cutoff)&(rank<=3)
        direction=np.where(mask,A[c],0.0)
        target_alignment=float(D[c]@direction)
        rivals=[float(D[r]@direction) for r in range(20) if r!=c and np.any(D[r])]
        row_scores.append(target_alignment)
        print("edit",j,"cutoff",cutoff,"features",int(mask.sum()),
              "target alignment",round(target_alignment,6),
              "changed-rival alignments",[round(x,6) for x in rivals])
    scores.append(row_scores[1])
raises=(np.array(scores)>0).astype(np.float64)
assert raises.shape==(10,)
assert np.array_equal(raises,np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
