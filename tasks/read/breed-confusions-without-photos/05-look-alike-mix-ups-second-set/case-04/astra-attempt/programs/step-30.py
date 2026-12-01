# WHY: Describe EXECUTE results by the fixed breed and framing groups; no regression, optimization, or probe adaptation.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8) for p in range(1,25)])
print("Mean logits:\n",L.mean(0))
print("Mean full softmax:\n",softmax(L,axis=2).mean(0))
for name,q in [("cats",[0,3,5,6]),("dogs",[1,2,4,7])]:
    print(name,"order",q)
    print("Mean within-quad softmax:\n",softmax(L[:,q][:,:,q],axis=2).mean(0))
    for mode in range(4):
        print("framing",mode,"mean logits:\n",L[mode::4][:,q][:,:,q].mean(0))
np.save("/work/logits_first24.npy",L)
