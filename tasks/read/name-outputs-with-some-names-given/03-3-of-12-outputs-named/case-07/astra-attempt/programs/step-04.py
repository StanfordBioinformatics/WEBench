# WHY: Examine output-row geometry under several fixed weight-only metrics; no network inputs or behavior are used.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]; A=W["fc1_w"]
def cos(X):
    X=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-15)
    return X@X.T
modes={
    "positive_fc2":np.maximum(F,0),
    "negative_fc2":np.minimum(F,0),
    "centered_fc2":F-F.mean(axis=0),
    "positive_head_product":np.maximum(F@A,0),
    "positive_fc2_then_head":np.maximum(F,0)@A,
}
# Factorize the nonnegative part of the output-weight tensor through the head weight tensor.
# The targets are rows of the supplied weight tensor, not observed or generated activations.
for ridge in [0.1,1.]:
    AA=np.concatenate([A,np.sqrt(ridge)*np.eye(128)],axis=0)
    Z=np.array([nnls(AA,np.r_[np.maximum(row,0),np.zeros(128)])[0] for row in F])
    modes[f"nonnegative_weight_factorization_{ridge}"]=Z
for name,X in modes.items():
    C=cos(X)
    print("\n",name,"\n",C)
    for u in [0,1,2,6,10,11]:
        ix=np.argsort(C[u])[-5:-1][::-1]
        print(u,list(zip(ix,np.round(C[u,ix],3))))
np.savez("/work/head_geometries.npz",**modes)
