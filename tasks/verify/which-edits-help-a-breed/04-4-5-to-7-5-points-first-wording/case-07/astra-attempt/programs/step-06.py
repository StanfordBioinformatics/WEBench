# WHY: Summarize class-supporting edit directions and save the weight-only inferred verdict vector without modifying any supplied array.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
raises=np.array([1,0,0,1,1,1,0,1,1,1],dtype=np.float64)
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    print("Edit",j,"target",c)
    for threshold in [0.05,0.07,0.09]:
        mask=(F[c]>threshold)&(abs(d)>0.004)
        vals=d[mask]
        print("  class-weight threshold",threshold,
              "selected",int(mask.sum()),
              "positive",int((vals>0).sum()),
              "negative",int((vals<0).sum()),
              "alignment",float(d[mask]@F[c,mask]))
    mask=(F[c]>0.05)&(abs(d)>0.004)
    assert mask.any()
    assert np.all(d[mask]>0) if raises[j] else np.all(d[mask]<0)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises.tolist())
