# WHY: Summarize measured flip sensitivity and prepare predetermined image transformations; no network computation or fitting occurs.
import json
import numpy as np
from scipy.special import softmax
from scipy.ndimage import zoom

labels = np.load("/work/photo_breed.npy")
original = np.load("/work/original_probs.npy")
flipped = softmax(np.concatenate([
    np.load(f"/work/pass_{k}.npz")["source__outputs"] for k in range(5, 9)
]).astype(np.float64), axis=1)
paired = (original + flipped) / 2
np.save("/work/flipped_probs.npy", flipped)
np.save("/work/paired_probs.npy", paired)
np.set_printoptions(precision=4, suppress=True)
for j in range(8):
    print(j, "flip mean:", flipped[labels == j].mean(axis=0))
    print(j, "paired mean:", paired[labels == j].mean(axis=0))
for j in [2, 5]:
    print("Per-photo paired probabilities, breed", j, "\n", paired[labels == j])

indices = np.concatenate([np.flatnonzero(labels == j) for j in [0, 2, 3, 5]])
photos = np.asarray(W["photos"], dtype=np.float32)[indices]
np.save("/work/diagnostic_indices.npy", indices)
pad = np.pad(photos, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="reflect")
base_views = []
for dy, dx in [(-4, 0), (4, 0), (0, -4), (0, 4)]:
    view = pad[:, :, 4-dy:68-dy, 4-dx:68-dx]
    base_views.append((f"shift_dy{dy}_dx{dx}", view))
for border in [4, 8]:
    crop = photos[:, :, border:64-border, border:64-border]
    view = zoom(crop, (1, 1, 64/crop.shape[2], 64/crop.shape[3]),
                order=1, mode="nearest", prefilter=False)
    base_views.append((f"central_crop_border{border}", view))
manifest = []
for name, view in base_views:
    for flip in [False, True]:
        v = len(manifest)
        transformed = view[:, :, :, ::-1] if flip else view
        paths = []
        for b in range(2):
            path = f"/work/diagnostic_v{v:02d}_b{b}.npy"
            np.save(path, transformed[b*16:(b+1)*16].astype(np.float32))
            paths.append(path)
        manifest.append({"view": v, "description": name + ("_flip" if flip else ""), "paths": paths})
with open("/work/diagnostic_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print("Diagnostic photograph indices:", indices.tolist())
print("Fixed views:", [(m["view"], m["description"]) for m in manifest])
