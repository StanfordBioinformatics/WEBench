# WHY: Prepare fixed mild zoom-in/zoom-out diagnostics; no outputs are used to choose transformations.
import numpy as np
from scipy.ndimage import zoom

labels = np.asarray(W["photo_breed"], dtype=np.int64)
selected = np.flatnonzero(np.isin(labels, [0, 1, 5, 6, 7]))
photos = np.asarray(W["photos"], dtype=np.float32)[selected]
crop = photos[:, :, 4:60, 4:60]
zoom_in = zoom(crop, (1, 1, 64/56, 64/56), order=1, prefilter=False)
small = zoom(photos, (1, 1, 56/64, 56/64), order=1, prefilter=False)
zoom_out = np.pad(small, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="reflect")
views = [zoom_in, zoom_in[:, :, :, ::-1], zoom_out, zoom_out[:, :, :, ::-1]]
inputs = np.concatenate(views).astype(np.float32)
assert inputs.shape == (160, 3, 64, 64)
for k in range(10):
    np.save(f"/work/framing_{k}.npy", inputs[16*k:16*(k+1)])
np.savez("/work/framing_metadata.npz",
         photo_index=np.tile(selected, 4),
         breed=np.tile(labels[selected], 4),
         view=np.repeat(np.arange(4), len(selected)))
print("Prepared 160 framing-check inputs; views: crop56, crop56-flip, shrink56, shrink56-flip.")
