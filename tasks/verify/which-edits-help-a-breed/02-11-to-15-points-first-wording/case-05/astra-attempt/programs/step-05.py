# WHY: Analyze edit components against weight-derived class directions; no inputs or activations are evaluated.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[16,19,14,17,15,12,0,2,11,13]
Fc=F-F.mean(axis=0)
for j,c in enumerate(cs):
 D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
 sm=abs(d)<.005
 print("\nEDIT",j,"target",c,"small n",sm.sum(),"small mean",d[sm].mean())
 print("small coef by F target sign",
       [(sg,int(np.sum(sm & (F[c]>0 if sg=="pos" else F[c]<=0))),
         float(np.mean(d[sm & (F[c]>0 if sg=="pos" else F[c]<=0)]))) for sg in ["pos","neg"]])
 print("large target positive-weight count",np.sum((~sm)&(F[c]>0)),
       "large target negative-weight count",np.sum((~sm)&(F[c]<=0)))
 for name,q in [("Fpos",np.maximum(F[c],0)), ("Fcpos",np.maximum(Fc[c],0)),
                ("Fexp",np.exp(20*Fc[c])), ("sumApos",np.maximum(A.sum(axis=1),0)),
                ("Fc",Fc[c])]:
  r=D@q
  print(name, "target",round(float(r[c]),6),
        "changed rivals",[(int(k),round(float(r[k]),6)) for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-9) if k!=c],
        "small part",round(float(d[sm]@q[sm]),6))
 inds=np.argsort(Fc[c])[-12:][::-1]
 print("top target coordinates (unit, F, centeredF, edit)",
       [(int(k),round(F[c,k],3),round(Fc[c,k],3),round(d[k],5)) for k in inds])
