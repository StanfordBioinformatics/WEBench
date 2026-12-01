# WHY: Summarize reflection sensitivity and prepare a fixed, symmetric translation robustness check.
import numpy as np
from scipy.special import softmax
photos = np.load("/work/original_photos.npy")
labels = np.load("/work/photo_labels.npy")
base = np.load("/work/original_probabilities.npy")
flogits = np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(5,9)])
flip = softmax(flogits.astype(np.float64), axis=1)
np.save("/work/flip_probabilities.npy",flip)
np.set_printoptions(precision=4,suppress=True)
for j in range(8):
    a=base[labels==j].mean(axis=0)
    b=flip[labels==j].mean(axis=0)
    print(j, "original:",a, "flip:",b, "combined winner:", ((a+b)/2).argmax())
views = []
for reflected in [False,True]:
    for dy,dx in [(-2,0),(2,0),(0,-2),(0,2)]:
        x = photos[:,:,:,::-1] if reflected else photos
        padded=np.pad(x,((0,0),(0,0),(2,2),(2,2)),mode="reflect")
        shifted=padded[:,:,2-dy:66-dy,2-dx:66-dx].copy()
        v=len(views)+2
        for k in range(4):
            np.save(f"/work/view_{v}_batch_{k}.npy",shifted[k*16:(k+1)*16])
        views.append((v,reflected,dy,dx))
print("Prepared view identifiers (view, horizontal reflection, dy, dx):",views)
np.save("/work/shift_view_manifest.npy", np.array(views,dtype=np.int64))
