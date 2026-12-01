# WHY: Inspect supplied-array metadata and save the labelled photos as EXECUTE inputs.
import numpy as np
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
print("Arrays:", [(k, np.asarray(v).shape) for k, v in W.items()])
photos = np.asarray(W["photos"], dtype=np.float32)
breeds = np.asarray(W["photo_breed"], dtype=np.int64)
print("Photo labels:", breeds.tolist())
print("Photo range:", float(photos.min()), float(photos.max()))
np.save("/work/photos.npy", photos)
np.save("/work/photo_breed.npy", breeds)
# Both original and horizontal-reflected photos, in a fixed order.
np.save("/work/photos_flip.npy",
        np.concatenate([photos, photos[:, :, :, ::-1]], axis=0).copy())
for name in ["fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)))
print("Output biases:", np.asarray(W["fc2_b"]).tolist())
