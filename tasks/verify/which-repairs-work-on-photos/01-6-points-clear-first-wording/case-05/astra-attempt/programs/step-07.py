# WHY: Check sign constraints suggested by the stated mislabelling mechanism, using edits only.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
others=[1,2,3,4,6,8,9,10,11]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j in range(10):
    x=D2[j][others,:128]
    neg=np.minimum(x,0); pos=np.maximum(x,0)
    print("j",j,"forgotten weights negative count",np.sum(x < -1e-7),
          "negative/positive norm",np.linalg.norm(neg),np.linalg.norm(pos),
          "min/max",x.min(),x.max(),
          "forgotten bias corrections",D2[j][others,-1])
    print("neg norm by class", np.linalg.norm(neg,axis=1))
E2=np.load("/work/relations.npz")["E2"]
print("clean family E2 forgotten minimum",E2[others].min())
print("clean family E2 row corrections min",E2.min(axis=1))
# Source coefficient magnitudes along columns untouched by all main repairs.
zero=np.flatnonzero(np.linalg.norm(D1[4],axis=1)<1e-12)
print("unchanged fc1 rows",zero)
print("D2 clean at these hidden columns\n",E2[:,zero])
