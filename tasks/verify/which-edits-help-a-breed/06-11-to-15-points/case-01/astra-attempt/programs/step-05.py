# WHY: Check class-selective edit alignment across fixed thresholds and isolate exact opposite-row transfers.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"target",c)
    for t in [0,.04,.06,.075,.08,.085,.09,.1]:
        mask=F[c]>t
        print("threshold",t,"n",mask.sum(),"dot",round(float(d[mask]@F[c,mask]),6),
              "sum",round(float(d[mask].sum()),6),
              "pos/neg",int(np.sum(d[mask]>0)),int(np.sum(d[mask]<0)))
    idx=np.flatnonzero(F[c]>.08)
    print("strong feature edits:",[(int(k),round(float(F[c,k]),5),round(float(d[k]),6)) for k in idx])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(rows)==2:
        r=next(int(r) for r in rows if r!=c)
        mask=np.isclose(d,-D[r],rtol=1e-10,atol=1e-12)&(abs(d)>.005)
        print("opposite transfer n",mask.sum(),"target signs",np.unique(np.sign(d[mask])),
              "min Ftarget",float(F[c,mask].min()),"max Ftarget",float(F[c,mask].max()))
        print("transfer equals Ftarget>0.08?",np.array_equal(mask,F[c]>.08))
