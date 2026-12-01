# WHY: Summarize completed measurements and prepare fixed crops, without optimizing against network behavior.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

logits = np.stack([
    np.concatenate([np.load(f"/work/pass_{k}.npz")["source__outputs"],
                    np.load(f"/work/pass_{k+1}.npz")["source__outputs"]])
    for k in range(1,37,2)
])
p = softmax(logits, axis=-1)
labels = np.load("/work/photo_breed.npy").astype(int)
per_photo = p.mean(0)
means = np.array([per_photo[labels==j].mean(0) for j in range(8)])
np.save("/work/grid_probs.npy", p)
np.save("/work/grid_photo_means.npy", per_photo)
np.set_printoptions(precision=4, suppress=True)
print("18-view grid means:\n", means)
print("Grid winners:", means.argmax(1))
print("Winners for each separate view:\n",
      np.stack([np.array([q[labels==j].mean(0) for j in range(8)]).argmax(1) for q in p]))

ids = np.flatnonzero(np.isin(labels, [0,1,6,7]))
photos = np.load("/work/photos.npy")[ids]
np.save("/work/crop_photo_indices.npy", ids)
specs = []
for size in (60,56,48):
    start = (64-size)//2
    for flip in (False,True):
        specs.append((size,start,start,flip))
for top,left in ((0,0),(0,8),(8,0),(8,8)):
    for flip in (False,True):
        specs.append((56,top,left,flip))
for i,(size,top,left,flip) in enumerate(specs):
    crop = photos[:,:,top:top+size,left:left+size]
    resized = zoom(crop,(1,1,64/size,64/size),order=1)
    if flip:
        resized = resized[...,::-1]
    np.save(f"/work/crop_{i}.npy", resized.copy())
np.save("/work/crop_specs.npy", np.asarray(specs,dtype=int))
print("Crop photo indices:",ids)
print("Fixed crop specs [size, top, left, flip]:\n", np.asarray(specs,dtype=int))
