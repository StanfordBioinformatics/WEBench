# WHY: Summarize completed measurements without fitting or evaluating a network in Python.
import numpy as np
from scipy.special import softmax
p=np.stack([
    softmax(np.concatenate([np.load(f"/work/pass_{2*v+h+1}.npz")["source__outputs"]
                            for h in range(2)]),axis=1)
    for v in range(18)
])
labels=np.load("/work/photo_labels.npy").astype(int)
np.set_printoptions(precision=4,suppress=True)
for name,idx in [("Original",[0]),("Original plus flip",[0,1]),
                 ("Translation panel",list(range(18)))]:
    photo_mean=p[idx].mean(axis=0)
    means=np.array([photo_mean[labels==j].mean(axis=0) for j in range(8)])
    print(name,"\n",means,"\nTop units:",means.argmax(axis=1))
print("Panel photo means, breed 0:\n",p[:,labels==0].mean(axis=0))
print("Panel photo means, breed 5:\n",p[:,labels==5].mean(axis=0))
np.save("/work/probabilities_views_00_17.npy",p)
