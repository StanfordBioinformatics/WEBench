# WHY: Compute descriptive probability summaries and prepare fixed crops without fitting or optimization.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
np.set_printoptions(precision=4, suppress=True, linewidth=160)
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(1,19)])
p = softmax(z.astype(np.float64), axis=-1)
np.save("/work/grid_probabilities.npy", p)
print("Grid mean per photograph:\n", p.mean(0))
print("Grid mean per breed:\n", p.mean(0).reshape(8,2,8).mean(1))
print("Unflipped mean per breed:\n", p[:9].mean(0).reshape(8,2,8).mean(1))
print("Flipped mean per breed:\n", p[9:].mean(0).reshape(8,2,8).mean(1))
print("Per-breed winners in each view:\n", p.reshape(18,8,2,8).mean(2).argmax(-1))
photos = np.load("/work/photos.npy")
schedule = []
for size in [56,48]:
    d = 64-size
    for y,x in [(d//2,d//2),(0,0),(0,d),(d,0),(d,d)]:
        crop = photos[:,:,y:y+size,x:x+size]
        resized = zoom(crop, (1,1,64/size,64/size), order=1, prefilter=False)
        for flip in [False,True]:
            k = len(schedule)+1
            out = resized[:,:,:,::-1] if flip else resized
            np.save(f"/work/crop_{k:02d}.npy", out.copy())
            schedule.append((k,size,y,x,flip))
print("Fixed crop schedule:", schedule)
np.save("/work/crop_schedule.npy", np.array(schedule, dtype=np.int64))
