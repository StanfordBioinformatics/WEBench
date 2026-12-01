# WHY: Prepare fixed small translations to assess sensitivity of the two closest breed decisions.
import numpy as np
photos = np.asarray(W["photos"])
indices = np.r_[np.arange(8), np.arange(16, 24)]
base = photos[indices]
shifts = [(-2, 0), (2, 0), (0, -2), (0, 2)]
manifest = []
for flip in (False, True):
    view = base[:, :, :, ::-1].copy() if flip else base.copy()
    padded = np.pad(view, ((0,0), (0,0), (2,2), (2,2)), mode="edge")
    for dy, dx in shifts:
        shifted = padded[:, :, 2-dy:66-dy, 2-dx:66-dx].copy()
        k = len(manifest)
        np.save(f"/work/sensitivity_{k}.npy", shifted)
        manifest.append((flip, dy, dx))
np.save("/work/sensitivity_manifest.npy", np.asarray(manifest, dtype=int))
print("Batch definitions (flip, dy, dx):", manifest)
print("Each batch: eight breed-0 photographs followed by eight breed-2 photographs.")
