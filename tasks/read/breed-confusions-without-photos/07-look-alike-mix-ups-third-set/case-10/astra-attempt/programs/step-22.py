# WHY: Analyze saved EXECUTE outputs and compare fixed candidate maps across pre-existing probe groups.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
Z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,17)])
P=softmax(Z,axis=-1)
print("Mean probabilities\n",P.mean(0))
maps=np.load("/work/prior_maps.npy")
def rank(A):
    scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
    for k in np.argsort(scores)[-5:][::-1]:
        print(maps[k],round(float(scores[k]),3))
print("Overall interpretations");rank(P.mean(0))
for mode in range(4):
    print("Framing/coat group",mode)
    print(P[mode::4].mean(0))
    rank(P[mode::4].mean(0))
# Compare the cat-output differences without forcing an output permutation.
q=[0,3,5,6]
print("Cat-only mean probabilities\n",softmax(Z[:,q][:,:,q],axis=-1).mean(0))
print("Mean (unit0-unit5), Birman/Siamese",
      (Z[:,0,0]-Z[:,0,5]).mean(),(Z[:,6,0]-Z[:,6,5]).mean())
print("Paired Birman-v-Siamese difference-of-differences",
      ((Z[:,0,0]-Z[:,0,5])-(Z[:,6,0]-Z[:,6,5])).mean())
np.savez("/work/summary_16.npz",Z=Z,mean_probability=P.mean(0))
