# WHY: Inspect the supplied weight arrays and their scales, without running the network.
import numpy as np
print(type(W))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",round(float(a.mean()),5),"std",round(float(a.std()),5),
          "min",round(float(a.min()),4),"max",round(float(a.max()),4))
np.savez('/work/weights.npz',**{k:np.asarray(W[k]) for k in W})
print("conv4 biases",np.round(W['conv4_b'],3))
print("fc2 biases",np.round(W['fc2_b'],3))
print("fc2 row norms",np.round(np.linalg.norm(W['fc2_w'],axis=1),3))
