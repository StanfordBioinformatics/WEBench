# WHY: Inspect the supplied arrays and save the labelled photographs for EXECUTE.
import numpy as np
print("Arrays:", [(k, np.asarray(W[k]).shape) for k in W])
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
print("Breed labels:", labels)
print("Photo range:", float(photos.min()), float(photos.max()))
np.save("/work/supplied_photos.npy", photos.astype(np.float32))
np.save("/work/photo_breed.npy", labels)
