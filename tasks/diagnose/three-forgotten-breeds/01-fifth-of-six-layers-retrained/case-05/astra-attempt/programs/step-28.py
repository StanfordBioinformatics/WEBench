# WHY: Solve weight-only BN-centering relations in untouched conv4 and inspect their conv5 bias alignments.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
C=np.zeros((96,96)); small=w["conv4_w"].sum((2,3))
for g in range(4): C[g*24:(g+1)*24,g*24:(g+1)*24]=small[g*24:(g+1)*24]
B=w["conv5_w"].sum((2,3)); A=w["conv6_w"].sum((2,3))
D=(w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"]@A
D/=np.linalg.norm(D,axis=1,keepdims=True)
for prior in [.4,.7,1.]:
  for ridge in [.1,1.,10.]:
    X=np.column_stack([C,-np.ones(96)])
    rp=np.r_[np.full(96,ridge),.01*ridge]
    pr=np.r_[np.full(96,prior),-.1]
    XX=np.vstack([X,np.diag(np.sqrt(rp))])
    yy=np.r_[-w["conv4_b"],np.sqrt(rp)*pr]
    sol=lsq_linear(XX,yy,bounds=(np.r_[np.full(96,.05),-1.],np.r_[np.full(96,2.),1.])).x
    m=sol[:96]
    print("prior/ridge",prior,ridge,"centering range",np.round(np.quantile(m,[0,.25,.5,.75,1]),2))
    for add in [0,.15,.3]:
      # Fixed residual-block offset hypotheses, not an activation calculation.
      r=w["conv5_b"]+B@(m+add)
      r-=r.mean()
      score=D@r
      print("offset",add,"score",np.round(score,2),"low",np.argsort(score)[:6])
