# WHY: Prepare fixed, breed-preserving transformations for direct EXECUTE measurements.
import numpy as np
import json

photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=int)
manifest = []

def save_batches(prefix, images, ids, transform):
    for k in range(0, len(images), 16):
        path = f"/work/{prefix}_{k//16}.npy"
        np.save(path, np.ascontiguousarray(images[k:k+16]))
        manifest.append({"path": path, "ids": ids[k:k+16].tolist(),
                         "transform": transform})

ids_all = np.arange(64)
save_batches("flip", photos[:, :, :, ::-1], ids_all, "horizontal_flip")

ids = np.flatnonzero(np.isin(labels, [0, 1, 6, 7]))
for flip in (False, True):
    base = photos[ids]
    if flip:
        base = base[:, :, :, ::-1]
    for dy, dx in [(0, -2), (0, 2), (-2, 0), (2, 0)]:
        yy = np.clip(np.arange(64) - dy, 0, 63)
        xx = np.clip(np.arange(64) - dx, 0, 63)
        shifted = base[:, :, yy, :][:, :, :, xx]
        tag = f"shift_f{int(flip)}_dy{dy}_dx{dx}"
        save_batches(tag, shifted, ids, tag)

with open("/work/view_manifest.json", "w") as f:
    json.dump(manifest, f)
for i, item in enumerate(manifest, start=5):
    print("Planned pass", i, item["path"], "photo IDs:", item["ids"])
