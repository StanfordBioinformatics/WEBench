# WHY: Summarize saved EXECUTE logits; no network evaluation, fitting, or probe selection.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=140)
z=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    print("saved keys",f.files) if p==1 else None
    key=next(k for k in f.files if "outputs" in k)
    z.append(f[key])
z=np.concatenate(z).reshape(16,8,8)
print("Mean logits, rows = drawn breeds:\n",z.mean(axis=0))
pr=softmax(z,axis=-1)
print("Mean probabilities:\n",pr.mean(axis=0))
print("Argmax counts:")
for j in range(8):
    print(j,np.bincount(z[:,j].argmax(axis=1),minlength=8))
for inds in [[0,1,3,7],[2,4,5,6]]:
    print("Within-species conditional probabilities",inds)
    print(softmax(z[:,inds][:,:,inds],axis=-1).mean(axis=0))
print("Mean pairwise logit contrasts for all drawn breeds:")
for a,b in [(0,3),(1,7),(2,5),(4,6)]:
    print((a,b),(z[:,:,a]-z[:,:,b]).mean(axis=0))
np.save("/work/portrait_logits_first128.npy",z)
