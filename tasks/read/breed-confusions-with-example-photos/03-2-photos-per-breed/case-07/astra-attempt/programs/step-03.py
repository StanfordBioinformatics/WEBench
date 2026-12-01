# WHY: Summarize measured logits and prepare a fixed, label-preserving augmentation grid.
import numpy as np
from scipy.special import softmax

r = np.load("/work/pass_1.npz")
print("Result keys:", r.files)
z = np.asarray(r["source__outputs"])
p = softmax(z, axis=-1)
print("Per-photo probabilities:")
print(np.round(p, 3))
print("Per-breed mean probabilities:")
print(np.round(p.reshape(8, 2, 8).mean(axis=1), 3))

x = np.load("/work/supplied_photos.npy")
settings = []
for flip in [False, True]:
    for dy, dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4),
                   (-4,-4),(-4,4),(4,-4),(4,4)]:
        settings.append((flip, dy, dx))
        a = x[..., ::-1] if flip else x
        a = np.pad(a, ((0,0),(0,0),(4,4),(4,4)), mode="reflect")
        a = a[:, :, 4-dy:68-dy, 4-dx:68-dx].copy()
        k = len(settings)-1
        np.save(f"/work/aug_{k:02d}.npy", a)
np.save("/work/augmentation_settings.npy", np.asarray(settings, dtype=np.int64))
print("Augmentation indices:", list(enumerate(settings)))
