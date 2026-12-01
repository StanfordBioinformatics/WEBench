# WHY: Compare algebraic backward weight signatures under several fixed rectification rules; no forward activations or behavior-scored optimization are used.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
pairs=[(0,4),(3,1),(5,2),(6,7)]
F=W["fc2_w"]; A=W["fc1_w"]
K=W["conv1_w"]; dc=K.sum(axis=(2,3)); lum=K.sum(1)
tex=np.linalg.norm(lum-lum.mean((1,2),keepdims=True),axis=(1,2))
rawtex=np.linalg.norm(lum,axis=(1,2))
features=np.c_[tex,rawtex,dc[:,0]-dc[:,1],dc[:,0]-dc[:,2],dc.sum(1)]
def T(l):
    k=W[f"conv{l}_w"]
    if l!=4:return k.sum((2,3))
    t=np.eye(96)
    for g in range(4):t[g*24:(g+1)*24,g*24:(g+1)*24]+=k[g*24:(g+1)*24].sum((2,3))
    return t
for initial in ["classes","paircontrasts"]:
  for leak in [0.,.1,.3,.6,1.]:
    for unitnorm in [False,True]:
      M=F.copy() if initial=="classes" else np.array([F[c]-F[d] for c,d in pairs]+[F[d]-F[c] for c,d in pairs])
      M=M@A
      for l in [6,5,4,3,2]:
        M=np.maximum(M,0)+leak*np.minimum(M,0)
        t=T(l)
        if unitnorm:
            t=t/(np.linalg.norm(t,axis=1,keepdims=True)+1e-9)
        M=M@t
      M=np.maximum(M,0)+leak*np.minimum(M,0)
      M/=np.linalg.norm(M,axis=1,keepdims=True)
      D=np.array([M[c]-M[d] for c,d in pairs]) if initial=="classes" else M[:4]-M[4:]
      print(initial,"leak",leak,"normalize",unitnorm)
      print(D@features)
# Correlations between pair contrast directions at successive layers.
M=F@A
for l in [6,5,4,3,2,1]:
    D=np.array([M[c]-M[d] for c,d in pairs])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("pair-direction cosines at layer",l,"\n",D@D.T)
    if l>1:M=M@T(l)
