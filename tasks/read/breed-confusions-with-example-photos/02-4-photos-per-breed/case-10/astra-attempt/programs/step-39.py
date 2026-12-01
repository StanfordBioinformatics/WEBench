# WHY: Analyze EXECUTE results descriptively, preserving photograph-level dependence, and prepare fixed crop inputs.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
from itertools import product

views = []
for first in range(1, 37, 2):
    z = np.concatenate([np.load(f"/work/pass_{first}.npz")["source__outputs"],
                        np.load(f"/work/pass_{first+1}.npz")["source__outputs"]])
    views.append(softmax(z, axis=1))
p = np.stack(views)
np.save("/work/grid_probabilities.npy", p)
means = p.reshape(18,8,4,8).mean(axis=2)
per_photo = p.mean(axis=0).reshape(8,4,8)
boots = np.array(list(product(range(4), repeat=4)))
np.set_printoptions(precision=4, suppress=True)
print("Original means:\n", means[0])
print("Grid means:\n", means.mean(axis=0))
print("Original winners:", means[0].argmax(axis=1))
print("Grid winners:", means.mean(axis=0).argmax(axis=1))
for j in range(8):
    win = means[:,j].argmax(axis=1)
    bw = per_photo[j][boots].mean(axis=1).argmax(axis=1)
    print("Breed",j,
          "view winner counts:", np.bincount(win,minlength=8),
          "4-photo bootstrap winner fractions:", np.bincount(bw,minlength=8)/len(boots))
np.savez("/work/answer.npz", S=np.asarray(means[0], dtype=np.float64))

photos = np.asarray(W["photos"])
for k, size in enumerate([60, 56, 52]):
    start = (64-size)//2
    crop = photos[:,:,start:start+size,start:start+size]
    resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
    assert resized.shape == photos.shape
    for flip in [0,1]:
        x = resized[...,::-1] if flip else resized
        for half in range(2):
            np.save(f"/work/crop_{k}_{flip}_{half}.npy", x[16*half:16*(half+1)])
print("Prepared center crops of sizes 60, 56, 52, each in both orientations.")
