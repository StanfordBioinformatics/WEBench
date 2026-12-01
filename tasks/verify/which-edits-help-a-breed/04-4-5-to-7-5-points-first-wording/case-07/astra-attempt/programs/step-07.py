# WHY: Complete the weight-only alignment comparison and expose contrary coefficients rather than assuming a clean support split.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
proposed=[1,0,0,1,1,1,0,1,1,1]
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    print("\nEdit",j,"target",c)
    for threshold in [0.05,0.07,0.09,0.10]:
        mask=(F[c]>threshold)&(abs(d)>0.004)
        vals=d[mask]
        print(" threshold",threshold,"selected",int(mask.sum()),
              "positive",int((vals>0).sum()),"negative",int((vals<0).sum()),
              "alignment",round(float(d[mask]@F[c,mask]),7))
    contrary=(F[c]>0.05)&(abs(d)>0.004)&((d<0) if proposed[j] else (d>0))
    print(" contrary (unit, class weight, edit):",
          [(int(k),round(float(F[c,k]),6),round(float(d[k]),6)) for k in np.where(contrary)[0]])
    top=np.argsort(F[c])[-15:][::-1]
    print(" top 15 class weights and edits:",
          [(int(k),round(float(F[c,k]),4),round(float(d[k]),5)) for k in top])
