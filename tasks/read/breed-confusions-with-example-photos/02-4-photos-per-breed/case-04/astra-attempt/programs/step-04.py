# WHY: Summarize EXECUTE logits and prepare a fixed, breed-independent augmentation set.
# This performs image processing and output analysis only, not network evaluation or fitting.
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom
from pathlib import Path
import json

root = Path("/work")
photos = np.load(root / "photos.npy")
labels = np.load(root / "photo_breed.npy").astype(int)
outputs = []
for i in (1, 2):
    z = np.load(root / f"pass_{i}.npz")
    print(f"pass_{i} keys:", z.files)
    outputs.append(z["source__outputs"])
logits = np.concatenate(outputs)
prob = softmax(logits, axis=1)
means = np.stack([prob[labels == j].mean(axis=0) for j in range(8)])
np.save(root / "original_probs.npy", prob)
np.save(root / "original_means.npy", means)
np.set_printoptions(precision=4, suppress=True)
print("Original mean softmax probabilities, by breed:")
print(means)
print("Leading units:", means.argmax(axis=1).tolist())
print("Per-photo probabilities for Birman and Chihuahua:")
print(prob[:8])

views = [("original", photos), ("flip", photos[:, :, :, ::-1])]
for dy, dx in [(-4,0),(4,0),(0,-4),(0,4),(-4,-4),(-4,4),(4,-4),(4,4)]:
    pad = np.pad(photos, ((0,0),(0,0),(4,4),(4,4)), mode="edge")
    shifted = pad[:, :, 4-dy:68-dy, 4-dx:68-dx]
    views.append((f"shift_{dy}_{dx}", shifted))
    views.append((f"shift_{dy}_{dx}_flip", shifted[:, :, :, ::-1]))
for size in (60, 56, 52):
    start = (64-size)//2
    crop = photos[:, :, start:start+size, start:start+size]
    resized = zoom(crop, (1,1,64/size,64/size),
                   order=1, mode="nearest", prefilter=False, grid_mode=True)
    assert resized.shape == photos.shape
    views.append((f"center_crop_{size}", resized))
    views.append((f"center_crop_{size}_flip", resized[:, :, :, ::-1]))
for v, (name, array) in enumerate(views):
    for b in range(2):
        np.save(root / f"view_{v:02d}_{b}.npy", np.ascontiguousarray(array[16*b:16*(b+1)]))
manifest = [{"view": v, "name": name} for v, (name, _) in enumerate(views)]
(root / "views.json").write_text(json.dumps(manifest, indent=2))
print("Fixed view plan:", manifest)
