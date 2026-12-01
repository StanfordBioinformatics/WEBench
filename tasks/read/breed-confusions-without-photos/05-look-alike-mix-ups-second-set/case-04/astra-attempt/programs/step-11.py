# WHY: Summarize returned EXECUTE logits and probabilities by the preassigned probe breed, without fitting or changing probes.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
L=[]
for p in range(1,7):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    a=z[z.files[0]]
    print("saved output shape",a.shape) if p==1 else None
    L.append(np.asarray(a).reshape(2,8,8))
L=np.concatenate(L,axis=0)
print("Mean logits, rows intended breeds:\n",L.mean(axis=0))
print("Mean softmax:\n",softmax(L,axis=2).mean(axis=0))
cats=[0,3,5,6]; dogs=[1,2,4,7]
print("Within-cat softmax for intended cats:\n",softmax(L[:,cats][:,:,cats],axis=2).mean(axis=0))
print("Within-dog softmax for intended dogs:\n",softmax(L[:,dogs][:,:,dogs],axis=2).mean(axis=0))
np.save("/work/logits_first6.npy",L)
