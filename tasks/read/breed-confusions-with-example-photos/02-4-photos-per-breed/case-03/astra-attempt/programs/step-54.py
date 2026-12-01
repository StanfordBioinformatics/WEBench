# WHY: Summarize fixed crop measurements separately and prepare a pixel-preserving sampling-phase diagnostic.
import numpy as np
from scipy.special import softmax

z = np.stack([
    np.concatenate([
        np.load(f"/work/pass_{2*v+1}.npz")["source__outputs"],
        np.load(f"/work/pass_{2*v+2}.npz")["source__outputs"]
    ]) for v in range(24)
])
p = softmax(z, axis=-1)
np.save("/work/all_24_view_probs.npy", p)
for name, indices in [
    ("Original", [0]),
    ("Original and flip", [0,1]),
    ("Pixel-preserving grid", list(range(18))),
    ("Resized central crops", list(range(18,24)))
]:
    means = p[indices].mean(axis=0).reshape(8,4,8).mean(axis=1)
    print(name, "winners:", means.argmax(axis=1).tolist())
    print(np.round(means,4))

x = np.load("/work/photos.npy")
pad = np.pad(x, ((0,0),(0,0),(2,2),(2,2)), mode="reflect")
shift = pad[:,:,4:68,4:68]
assert shift.shape == x.shape
np.save("/work/phase_shift_batch_0.npy", shift[:16])
np.save("/work/phase_shift_batch_1.npy", shift[16:])
