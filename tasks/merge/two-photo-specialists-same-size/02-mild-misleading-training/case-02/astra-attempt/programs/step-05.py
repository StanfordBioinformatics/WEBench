# WHY: Decompose update tensors into class-head-aligned and orthogonal components using only weight products and SVD.
import numpy as np
from scipy.linalg import orth
for pre in ["A","B"]:
    O=W[pre+"_fc2_w"]; O=O-O.mean(0)
    F=W[pre+"_fc1_w"]; D=F-W["base_fc1_w"]
    Q=orth(O.T)
    R=D-Q@(Q.T@D)
    u,s,v=np.linalg.svd(R,full_matrices=False)
    sign=-1 if v[0].sum()<0 else 1
    v0=sign*v[0]; load=R@v0
    print("\n",pre,"fc1 orthogonal update sv",np.round(s[:20],4),
          "v0 posfrac",np.mean(v0>0),"sum",v0.sum())
    print("v0 highest channels",np.argsort(v0)[-30:][::-1])
    print("v0 lowest channels",np.argsort(v0)[:15])
    print("load quantiles",np.round(np.quantile(load,[0,.1,.25,.5,.75,.9,1]),4),
          "head-aligned frac",np.linalg.norm(Q.T@D)**2/np.linalg.norm(D)**2)
    print("negative loads fc1 rows",[(int(j),round(float(load[j]),3)) for j in np.argsort(load)[:30]])
    print("positive loads fc1 rows",[(int(j),round(float(load[j]),3)) for j in np.argsort(load)[-20:][::-1]])
    C=W[pre+"_conv6_w"].reshape(128,-1)
    DC=C-W["base_conv6_w"].reshape(128,-1)
    P=O@F
    Q=orth(P.T)
    R=DC-Q@(Q.T@DC)
    u,s,v=np.linalg.svd(R,full_matrices=False)
    sign=-1 if v[0].sum()<0 else 1
    v0=sign*v[0]; load=R@v0
    print(pre,"conv6 orthogonal update sv",np.round(s[:20],4),
          "v0 posfrac",np.mean(v0>0),"sum",v0.sum())
    print("load quantiles",np.round(np.quantile(load,[0,.1,.25,.5,.75,.9,1]),4),
          "head-aligned frac",np.linalg.norm(Q.T@DC)**2/np.linalg.norm(DC)**2)
    print("largest direction coordinates (input channel,vertical offset,value)",
          [(int(j//7),int(j%7),round(float(v0[j]),4)) for j in np.argsort(v0)[-20:][::-1]])
