# WHY: Summarize measured logits and prepare predetermined, label-preserving views.
import numpy as np
from scipy.special import softmax

r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = r["source__outputs"]
p = softmax(z, axis=1)
np.save("/work/baseline_probabilities.npy", p)
names = ["Abyssinian","Bengal","Chihuahua","Egyptian Mau",
         "Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
for j, name in enumerate(names):
    print(j, name, "photos", np.round(p[2*j:2*j+2], 3).tolist(),
          "mean", np.round(p[2*j:2*j+2].mean(0), 4).tolist())

x = np.load("/work/supplied_photos.npy")
# Fixed grid: original/flipped orientation and small reflected translations.
specs = []
for flip in [False, True]:
    for dy, dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4),
                   (-4,-4),(-4,4),(4,-4),(4,4)]:
        if not flip and dy == dx == 0:
            continue
        v = x[..., ::-1] if flip else x
        v = np.pad(v, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        v = v[:, :, 4-dy:68-dy, 4-dx:68-dx]
        k = len(specs)
        np.save(f"/work/view_{k:02d}.npy", np.ascontiguousarray(v))
        specs.append([int(flip),dy,dx])
np.save("/work/view_specs.npy", np.array(specs))
print("View files and [flip,dy,dx]:", list(enumerate(specs)))
