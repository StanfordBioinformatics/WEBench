# WHY: Inspect separate signed weight-path products and reconstructability of the leading fault set without evaluating the network.
import numpy as np
s=np.load("/work/source.npz"); B=s["W2"]; C=s["W3"]-s["W3"].mean(0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("positive W2 path class products\n",C@np.maximum(B,0))
print("negative W2 path class products\n",C@np.minimum(B,0))
bad=np.array([1,4,8]); good=np.array([i for i in range(12) if i not in bad])
print("retained",good)
for lam in [0,.1,.5,1]:
    coef=B[:,bad].T@B[:,good]@np.linalg.inv(B[:,good].T@B[:,good]+lam*np.eye(9))
    pred=coef@s["W1"][good]
    print("ridge",lam,"norms",np.linalg.norm(pred,axis=1),"coefficients\n",coef)
