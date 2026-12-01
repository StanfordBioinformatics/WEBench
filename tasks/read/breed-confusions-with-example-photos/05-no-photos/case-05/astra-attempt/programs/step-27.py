# WHY: Compare classifier-row geometry using only supplied weights, centered separately within each species.
import numpy as np
A=np.asarray(W["fc2_w"])
H=A@np.asarray(W["fc1_w"])
for name,B in [("fc2",A),("fc2_fc1",H)]:
    for q in [[0,3,5,6],[1,2,4,7]]:
        C=B[q]-B[q].mean(axis=0)
        norms=np.linalg.norm(C,axis=1)
        cos=C@C.T/np.outer(norms,norms)
        dist=np.sqrt(np.maximum(0,norms[:,None]**2+norms[None,:]**2-2*C@C.T))
        print(name,"units",q)
        print("centered norms",np.round(norms,3))
        print("centered cosines\n",np.round(cos,3))
        print("distances\n",np.round(dist,3))
