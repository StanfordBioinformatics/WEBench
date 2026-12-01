# WHY: Inspect the supplied arrays and save the photographs as EXECUTE inputs without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays:", [(k, np.shape(v)) for k,v in W.items()])
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/supplied_photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("labels:", labels.tolist())
print("pixel-space range:", float(photos.min()), float(photos.max()))
