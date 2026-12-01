# WHY: Summarize measured probabilities and prepare predetermined, label-preserving input transformations.
import numpy as np
from scipy.special import softmax
p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
print("Saved result keys:", p1.files)
key = p1.files[0]
logits = np.concatenate([p1[key], p2[key]], axis=0)
probs = softmax(logits, axis=-1)
labels = np.load("/work/photo_breed.npy").astype(int)
means = np.array([probs[labels == j].mean(axis=0) for j in range(8)])
np.save("/work/original_logits.npy", logits)
np.save("/work/original_probs.npy", probs)
np.set_printoptions(precision=4, suppress=True)
print("Original mean probabilities (rows = true breeds):\n", means)
print("Original winners:", means.argmax(axis=1))
print("Per-photo probabilities:")
for j in range(8):
    print(j, probs[labels == j])
photos = np.load("/work/photos.npy")
# These transformations are fixed in advance: all combinations of flip and
# translations of -3, 0, +3 pixels along each spatial axis.
metadata = []
k = 0
for flip in (False, True):
    for dy in (-3, 0, 3):
        for dx in (-3, 0, 3):
            if not flip and dy == 0 and dx == 0:
                continue
            base = photos[..., ::-1] if flip else photos
            pad = np.pad(base, ((0,0),(0,0),(3,3),(3,3)), mode="edge")
            shifted = pad[:,:,3-dy:67-dy,3-dx:67-dx].copy()
            np.save(f"/work/aug_{k}_first.npy", shifted[:16])
            np.save(f"/work/aug_{k}_second.npy", shifted[16:])
            metadata.append((k, int(flip), dy, dx))
            k += 1
np.save("/work/augmentation_metadata.npy", np.asarray(metadata))
print("Prepared transformations [id, flip, dy, dx]:\n", np.asarray(metadata))
