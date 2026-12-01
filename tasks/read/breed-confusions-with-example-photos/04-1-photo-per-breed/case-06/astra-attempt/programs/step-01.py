# WHY: Prepare the supplied photographs for EXECUTE and inspect their labels and ranges; no network computation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
photos = np.asarray(W["photos"])
labels = np.asarray(W["photo_breed"])
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("Labels:", labels)
print("Photos:", photos.shape, photos.dtype)
print("Ranges:", [(float(p.min()), float(p.max())) for p in photos])
