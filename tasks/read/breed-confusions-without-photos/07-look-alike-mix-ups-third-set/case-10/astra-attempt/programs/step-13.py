# WHY: Summarize EXECUTE measurements and compare already-enumerated interpretations; no fitting or network evaluation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
zs=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved keys",f.files)
    z=np.asarray(f[f.files[0]])
    zs.append(z.reshape(2,8,8))
Z=np.concatenate(zs,axis=0)
P=softmax(Z,axis=-1)
print("Mean softmax, breed rows:\n",P.mean(0))
print("Mean logits:\n",Z.mean(0))
print("Within-quad probabilities:")
cats=[0,3,5,6]; dogs=[1,2,4,7]
for q in [cats,dogs]:
    print(q,"\n",softmax(Z[:,q][:,:,q],axis=-1).mean(0))
maps=np.load("/work/prior_maps.npy")
A=P.mean(0)
# A fixed descriptive score of each prebuilt interpretation, not learned parameters.
scores=np.log(np.maximum(A[np.arange(8)[None,:],maps],1e-12)).sum(1)
print("Leading prebuilt interpretations:")
for k in np.argsort(scores)[-10:][::-1]:
    print(maps[k],round(scores[k],3))
print("Paired cat contrasts: mean logit difference for rendered Birman minus Siamese")
print((Z[:,0]-Z[:,6]).mean(0))
np.savez("/work/summary_08.npz",Z=Z,mean_probability=A)
