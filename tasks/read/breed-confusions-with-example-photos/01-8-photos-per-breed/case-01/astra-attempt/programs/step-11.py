# WHY: Compare measured flip results and prepare predetermined image transformations; no network evaluation or behavioral fitting occurs here.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

original = np.load("/work/original_probabilities.npy")
flipped_logits = np.concatenate([
    np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(5, 9)
]).reshape(8, 8, 8)
flipped = softmax(flipped_logits, axis=-1)
np.save("/work/flipped_probabilities.npy", flipped)
np.set_printoptions(precision=4, suppress=True)
print("Original means:\n", original.mean(axis=1))
print("Flipped means:\n", flipped.mean(axis=1))
print("Equal-orientation means:\n", ((original+flipped)/2).mean(axis=1))

photos = np.asarray(W["photos"])
manifest = []
t = 0
for mirror in (False, True):
    x = photos[:, :, :, ::-1] if mirror else photos
    padded = np.pad(x, ((0,0), (0,0), (4,4), (4,4)), mode="edge")
    for dy, dx in ((-4,0), (4,0), (0,-4), (0,4)):
        y = padded[:, :, 4-dy:68-dy, 4-dx:68-dx].copy()
        for b in range(4):
            np.save(f"/work/aug_{t}_batch{b}.npy", y[b*16:(b+1)*16].reshape(16, -1))
        manifest.append(f"{t}: mirror={mirror}, shift=(dy={dy},dx={dx}), edge padding")
        t += 1
for mirror in (False, True):
    x = photos[:, :, :, ::-1] if mirror else photos
    y = zoom(x[:, :, 4:60, 4:60], (1,1,64/56,64/56), order=1, prefilter=False)
    assert y.shape == photos.shape
    for b in range(4):
        np.save(f"/work/aug_{t}_batch{b}.npy", y[b*16:(b+1)*16].reshape(16, -1))
    manifest.append(f"{t}: mirror={mirror}, central 56x56 crop, bilinear resize to 64x64")
    t += 1
print("\n".join(manifest))
with open("/work/augmentation_manifest.txt", "w") as f:
    f.write("\n".join(manifest))
