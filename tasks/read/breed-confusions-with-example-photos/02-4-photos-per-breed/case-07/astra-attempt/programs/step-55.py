# WHY: Compare descriptive summaries of already measured views; no optimization, fitting, or network computation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=5,suppress=True,linewidth=150)
G=np.load("/work/probabilities_18views.npy")
L=np.stack([np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"]
                            for k in (37+2*v,38+2*v)]) for v in range(6)])
C=softmax(L,axis=-1)
np.save("/work/probabilities_crops.npy",C)
print("Primary grid means:\n",G.mean(axis=0).reshape(8,4,8).mean(axis=1))
print("Crop means:\n",C.mean(axis=0).reshape(8,4,8).mean(axis=1))
print("Crop winners by scale and orientation:\n",C.reshape(6,8,4,8).mean(axis=2).argmax(axis=2))
print("All 24 views, equal-view summary:\n",np.concatenate((G,C)).mean(axis=0).reshape(8,4,8).mean(axis=1))
print("All-view winners:",np.concatenate((G,C)).mean(axis=0).reshape(8,4,8).mean(axis=1).argmax(axis=1))
for name,P in [("grid",G),("crops",C)]:
    q=P.mean(axis=0).reshape(8,4,8)
    print(name,"Basset P(3)-P(0) by photo:",q[0,:,3]-q[0,:,0])
    print(name,"Ragdoll P(6)-P(5) by photo:",q[6,:,6]-q[6,:,5])
    print(name,"Siamese P(2)-P(7) by photo:",q[7,:,2]-q[7,:,7])
