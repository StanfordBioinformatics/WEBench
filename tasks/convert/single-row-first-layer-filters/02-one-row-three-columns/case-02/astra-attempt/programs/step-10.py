# WHY: Inspect the safeguarded weight tensor for coefficient artifacts only.
import numpy as np
from scipy.spatial.distance import cdist
z=np.load("/work/original_weights.npz")
s=np.load("/work/safeguarded_projection.npz")
m=np.load("/work/final_metric.npz")
w=s["w"]
idx=np.unravel_index(np.abs(w).argmax(),w.shape)
print("largest safeguarded coefficient:",idx,w[idx])
print("per-filter Euclidean norms",np.round(np.linalg.norm(w.reshape(32,-1),axis=1),3))
for i in [1,5,8,10,16,21,28]:
    print("filter",i,"\n",np.round(w[i,:,0,:],4))
p=m["params"]
tp=np.array([(0,x) for x in [-1,0,1]],float)
for ell in [p[0],p[0]*p[1]]:
    lengths=ell*2.**np.arange(6)
    d2=cdist(tp,tp,"sqeuclidean")
    D=.1+.9*np.exp(-d2[:,:,None]/(2*lengths**2)).mean(axis=2)
    print("target metric eigs",np.linalg.eigvalsh(D),
          "condition",np.linalg.cond(D))
print("RGB sums still preserved:",
      np.max(np.abs(w.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3)))))
