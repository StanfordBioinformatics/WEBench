# WHY: Prepare the supplied photographs for EXECUTE and record their true breed labels.
import numpy as np
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photos:", photos.shape, "range:", float(photos.min()), float(photos.max()))
print("Breed labels:", labels.tolist())
np.save("/work/supplied_photos.npy", photos.astype(np.float32))
np.save("/work/photo_breed.npy", labels)
