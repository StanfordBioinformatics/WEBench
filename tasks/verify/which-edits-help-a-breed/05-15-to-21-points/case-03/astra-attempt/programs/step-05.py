# WHY: Identify algebraic relationships among edited rows and compare coefficient groups with class weights.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
T=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(T):
 D=np.asarray(W[f"edit{j}_dw"])
 nz=np.flatnonzero(np.linalg.norm(D,axis=1))
 other=[r for r in nz if r!=c]
 print("\nEDIT",j,"target",c,"other",other)
 if other:
  r=other[0]
  eq=np.where((np.abs(D[c]+D[r])<1e-10)&(np.abs(D[c])>.004))[0]
  same=np.where((np.abs(D[c]-D[r])<1e-10)&(np.abs(D[c])>.004))[0]
  print("exact opposing (> .004):",eq)
  print("values:",np.round(D[c,eq],6))
  print("Ftarget there:",np.round(F[c,eq],6))
  print("exact same:",same)
 print("index, Dtarget, Dother (if any), Ftarget, fc1 rowsum")
 inds=np.argsort(-np.abs(D[c]))
 for i in inds[:35]:
  print(int(i),round(float(D[c,i]),6),
        round(float(D[other[0],i]),6) if other else "-",
        round(float(F[c,i]),6),round(float(A[i].sum()),4))
 for t in [.004,.01,.03,.1,.3,1,3,10,1000]:
  m=np.abs(D[c])<t
  v=np.maximum(F[c],0)
  print("cut",t,"count",m.sum(),"D dot F+ on mask",round(float(D[c,m]@v[m]),7),
        "rest",round(float(D[c,~m]@v[~m]),7))
