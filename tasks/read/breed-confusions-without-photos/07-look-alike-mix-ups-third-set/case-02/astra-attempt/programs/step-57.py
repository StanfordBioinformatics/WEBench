# WHY: Produce final descriptive summaries of the two fixed probe families; no optimization or fitting.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4,suppress=True,linewidth=160)
portrait_passes=list(range(1,13))+list(range(29,49))
A=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in portrait_passes]).reshape(64,8,8)
B=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(13,29)]).reshape(64,4,8)
P=softmax(A,axis=-1)
Q=softmax(B,axis=-1)
print("Portrait mean softmax:\n",P.mean(axis=0))
print("Portrait mean logits:\n",A.mean(axis=0))
print("Profile mean softmax (Basset, Beagle, Cocker, Setter):\n",Q.mean(axis=0))
print("Portrait argmax counts:")
for j in range(8): print(j,np.bincount(A[:,j].argmax(axis=1),minlength=8))
print("Profile argmax counts:")
for k,j in enumerate([0,1,3,4]): print(j,np.bincount(B[:,k].argmax(axis=1),minlength=8))
print("Cat within-quad mean probabilities, rows/columns 2,5,6,7:")
ids=[2,5,6,7]
print(softmax(A[:,ids][:,:,ids],axis=-1).mean(axis=0))
print("Dog within-quad mean probabilities, portrait then profile, rows/columns 0,1,3,4:")
ids=[0,1,3,4]
print(softmax(A[:,ids][:,:,ids],axis=-1).mean(axis=0))
print(softmax(B[:,:,ids],axis=-1).mean(axis=0))
np.savez("/work/probe_observations.npz",portrait_logits=A,profile_logits=B,
         portrait_mean=P.mean(axis=0),profile_mean=Q.mean(axis=0))
