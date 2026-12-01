# WHY: Aggregate observed logits and probabilities from fixed probe banks, without fitting any model or answer.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=150)
A=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,13)]).reshape(24,8,8)
B=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(13,29)]).reshape(64,4,8)
print("Portrait means, 24 per breed:\n",softmax(A,axis=-1).mean(axis=0))
print("Profile means; rows Basset, Beagle, Cocker, Setter:\n",softmax(B,axis=-1).mean(axis=0))
print("Profile mean logits:\n",B.mean(axis=0))
ids=[0,1,3,4]
print("Profile within-dog mean softmax:\n",softmax(B[:,:,ids],axis=-1).mean(axis=0))
for k in range(4):
    print("Profile framing/palette stratum",k,"mean probabilities:\n",softmax(B[k::4],axis=-1).mean(axis=0))
np.savez("/work/probe_observations_partial.npz",portrait_logits=A,profile_logits=B)
