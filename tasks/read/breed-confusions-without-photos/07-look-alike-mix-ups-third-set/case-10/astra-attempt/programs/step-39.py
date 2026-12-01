# WHY: Summarize the fixed 512-probe measurements without changing probes, weights, or candidate maps.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=140)
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,33)])
P=softmax(Z,axis=-1)
A=P.mean(0)
print("Mean probabilities\n",A)
maps=np.load("/work/prior_maps.npy")
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
for k in np.argsort(scores)[-8:][::-1]:
    print(maps[k],round(float(scores[k]),3))
print("Cat within-quad means\n",softmax(Z[:,[0,3,5,6]][:,:,[0,3,5,6]],axis=-1).mean(0))
print("Paired cat unit0-versus-unit5 contrast",
      ((Z[:,0,0]-Z[:,0,5])-(Z[:,6,0]-Z[:,6,5])).mean())
np.savez("/work/summary_32.npz",Z=Z,mean_probability=A)
