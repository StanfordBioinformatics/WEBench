# WHY: Summarize EXECUTE measurements and prepare one pixel-preserving translation.
import numpy as np
from scipy.special import softmax

p=np.stack([
    softmax(np.concatenate([np.load(f"/work/pass_{2*v+h+1}.npz")["source__outputs"]
                            for h in range(2)]),axis=1)
    for v in range(24)
])
labels=np.load("/work/photo_labels.npy").astype(int)
np.save("/work/probabilities_views_00_23.npy",p)
np.set_printoptions(precision=4,suppress=True)
for name,idx in [("Translations and flips",range(18)),
                 ("Resized crops",range(18,24)),("All 24 views",range(24))]:
    pm=p[list(idx)].mean(axis=0)
    means=np.array([pm[labels==j].mean(axis=0) for j in range(8)])
    print(name, "\n",means,"\nTop units:",means.argmax(axis=1))
x=np.load("/work/photos_original.npy")
pad=np.pad(x,((0,0),(0,0),(2,2),(2,2)),mode="reflect")
translated=pad[:,:,:64,:64].copy()
np.save("/work/phase2_0.npy",translated[:16])
np.save("/work/phase2_1.npy",translated[16:])
