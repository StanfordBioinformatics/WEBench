# WHY: Summarize measured crop effects and prepare a fixed, symmetric photometric sensitivity test.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=4, suppress=True, linewidth=160)
p = softmax(np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"] for i in range(19,39)]).astype(np.float64), axis=-1)
np.save("/work/crop_probabilities.npy", p)
for title, a in [("56-pixel crops",p[:10]),("48-pixel crops",p[10:]),("All crops",p)]:
    print(title, "per-breed means:\n", a.mean(0).reshape(8,2,8).mean(1))
photos = np.load("/work/photos.npy")
luminance = (photos * np.array([.299,.587,.114],dtype=np.float32)[None,:,None,None]).sum(axis=1,keepdims=True)
views = [
    ("contrast_0.8", .8*photos),
    ("contrast_1.2", 1.2*photos),
    ("brightness_minus_0.2", photos-.2),
    ("brightness_plus_0.2", photos+.2),
    ("saturation_0.7", luminance+.7*(photos-luminance)),
    ("saturation_1.3", luminance+1.3*(photos-luminance))
]
schedule=[]
for name, a in views:
    a=np.clip(a,-2,2).astype(np.float32)
    for flip in [False,True]:
        k=len(schedule)+1
        np.save(f"/work/photometric_{k:02d}.npy", (a[:,:,:,::-1] if flip else a).copy())
        schedule.append((k,name,flip))
print("Fixed photometric schedule:",schedule)
