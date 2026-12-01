# WHY: Inspect the supplied data and save the photographs unchanged for EXECUTE.
import numpy as np
print("Arrays:", list(W.keys()))
print("Photo labels:", np.asarray(W["photo_breed"]).tolist())
photos = np.asarray(W["photos"])
print("Photos:", photos.shape, photos.dtype, "range", float(photos.min()), float(photos.max()))
np.save("/work/supplied_photos.npy", photos)
np.save("/work/photo_breed.npy", np.asarray(W["photo_breed"]))
