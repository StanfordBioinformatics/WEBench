# WHY: Inspect the supplied data and save it as EXECUTE input without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Arrays:", [(k, tuple(v.shape)) for k, v in W.items()])
print("Breed labels:", W["photo_breed"])
print("Photo range:", float(W["photos"].min()), float(W["photos"].max()))
np.save("/work/original_photos.npy", np.asarray(W["photos"], dtype=np.float32))
np.save("/work/photo_labels.npy", np.asarray(W["photo_breed"], dtype=np.int64))
