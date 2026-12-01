# WHY: Summarize the crop measurements separately and prepare fixed photometric checks.
import numpy as np
from scipy.special import softmax
z = np.stack([np.load(f"/work/pass_{i}.npz")["source__outputs"]
              for i in range(19,39)])
p = softmax(z, axis=-1)
np.save("/work/crop_probabilities.npy", p)
np.set_printoptions(precision=4, suppress=True, linewidth=150)
for label, q in [("56-pixel crops",p[:10]), ("48-pixel crops",p[10:])]:
    m = q.mean(0).reshape(8,2,8).mean(1)
    print(label, "\n", m, "\nLeading units:", m.argmax(1))
x = np.load("/work/supplied_photos.npy")
rgb = (x+2)/4
gray = (rgb*np.array([0.299,0.587,0.114])[None,:,None,None]).sum(1,keepdims=True)
variants = [
    ("brightness_minus", rgb-0.04),
    ("brightness_plus", rgb+0.04),
    ("contrast_minus", 0.5+0.9*(rgb-0.5)),
    ("contrast_plus", 0.5+1.1*(rgb-0.5)),
    ("saturation_minus", gray+0.8*(rgb-gray)),
    ("saturation_plus", gray+1.2*(rgb-gray)),
]
specs=[]
for name,v in variants:
    v = np.clip(v,0,1)*4-2
    for flip in (False,True):
        k=len(specs)
        np.save(f"/work/photometric_{k:02d}.npy",
                np.ascontiguousarray(v[...,::-1] if flip else v))
        specs.append((name,flip))
print("Photometric files:", list(enumerate(specs)))
