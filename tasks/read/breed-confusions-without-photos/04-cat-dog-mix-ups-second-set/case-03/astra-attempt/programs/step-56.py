# WHY: Summarize the fixed 3-D-style EXECUTE results descriptively and compare
# their contrasts with the earlier fixed ensemble. No model is run or fitted.
import numpy as np
from scipy.special import softmax
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(33,49)])
P=softmax(L,axis=1)
labels=np.tile(np.arange(8),32)
print("3-D-style mean probabilities:\n",np.round(np.array([P[labels==j].mean(0) for j in range(8)]),3))
for d,c in [(0,2),(1,4),(3,6),(7,5)]:
    z=L[:,d]-L[:,c]
    zd=z[labels==d]; zc=z[labels==c]
    diff=zd-zc
    print("dog/cat",d,c,"paired logit means",round(zd.mean(),3),round(zc.mean(),3),
          "difference",round(diff.mean(),3),"positive fraction",round(np.mean(diff>0),3))
np.savez("/work/threeD_results.npz",logits=L,probabilities=P,labels=labels)
original=np.load("/work/weights_copy.npz")
print("All supplied weight arrays unchanged:",
      all(np.array_equal(W[k],original[k]) for k in W))
