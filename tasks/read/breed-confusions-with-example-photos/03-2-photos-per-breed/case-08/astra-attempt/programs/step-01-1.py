# WHY: Inspect the supplied arrays and prepare the photographs for authorized EXECUTE calls; no network computation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print({k: (v.shape, str(v.dtype)) for k, v in W.items()})
photos = np.asarray(W["photos"], dtype=np.float32)
labels = np.asarray(W["photo_breed"], dtype=np.int64)
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", labels)
print("Labels:", labels.tolist())
print("Pixel range:", float(photos.min()), float(photos.max()))
np.savez("/work/read_weights.npz", **{k:v for k,v in W.items() if k not in ("photos","photo_breed")})
