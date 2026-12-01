# WHY: Summarize final recorded controls; no fitting, optimization, or further network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def read(p):
    return np.load(f"/work/pass_{p}.npz")["source__outputs"]
L=np.concatenate([read(p).reshape(2,8,8) for p in [20,43,44,45,46,47,48,49]],axis=0)
print("Completed geometric close-up mean probabilities:\n",softmax(L,axis=-1).mean(axis=0))
d=(L[:,0,7]-L[:,0,2])-(L[:,1,7]-L[:,1,2])
print("Geometric close-up hound contrast: mean, median, positive fraction",
      d.mean(),np.median(d),(d>0).mean())
B=np.concatenate([read(p).reshape(2,2,4,8) for p in [37,38,39,40]],axis=0)
contr=(B[:,0,:,7]-B[:,0,:,2])-(B[:,1,:,7]-B[:,1,:,2])
print("Hound contrast by equal blaze width [0,.10,.25,.40]:",contr.mean(axis=0))
wide_vs_narrow=(B[:,0,3,7]-B[:,0,3,2])-(B[:,1,0,7]-B[:,1,0,2])
print("Broad-blaze Basset versus no-blaze Beagle contrast:",wide_vs_narrow.mean(),
      "positive fraction",(wide_vs_narrow>0).mean())
C=np.concatenate([read(p).reshape(8,2,8) for p in [41,42]],axis=0)
print("Blue-point Ragdoll / matched Setter mean probabilities:\n",
      softmax(C,axis=-1).mean(axis=0))
print("Their mean unit4-minus-unit6 logits:",(C[:,:,4]-C[:,:,6]).mean(axis=0))
for p in [1,50]:
    G=read(p).reshape(8,2,8)
    print("Background pass",p,"outdoor-minus-indoor mean logits:",
          (G[:,1]-G[:,0]).mean(axis=0))
print("Original supplied arrays unchanged:",
      all(np.array_equal(W[k],np.load('/work/weights_copy.npz')[k]) for k in W))
