# WHY: Summarize edits on strong target-class weight directions and save the inferred verdict vector.
import numpy as np
F=np.asarray(W["fc2_w"])
classes=[8,17,3,9,19,0,13,11,12,15]
raises=np.array([1.,1.,0.,1.,1.,1.,0.,1.,0.,1.],dtype=np.float64)
for j,c in enumerate(classes):
    v=np.asarray(W[f"edit{j}_dw"])[c]
    support=(F[c]>0.08)&(abs(v)>0.004)
    print("edit",j,"strong-target terms",int(support.sum()),
          "positive",int(np.sum(v[support]>0)),
          "negative",int(np.sum(v[support]<0)),
          "sum",float(v[support].sum()))
    scores=[]
    for k in [8,12,16,20]:
        ix=np.argsort(F[c]-F.mean(axis=0))[-k:]
        scores.append(float(v[ix].sum()))
    print("top-8/12/16/20 target-direction sums:",np.round(scores,6))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
