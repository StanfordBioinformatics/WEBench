# WHY: Save the supplied photographs as EXECUTE inputs and verify their labels and pixel range.
import numpy as np
print("Labels:", np.asarray(W["photo_breed"]))
p = np.asarray(W["photos"], dtype=np.float32)
print("Photos:", p.shape, p.dtype, "range:", float(p.min()), float(p.max()))
np.save("/work/supplied_photos.npy", p)
np.save("/work/photo_breed.npy", np.asarray(W["photo_breed"], dtype=np.int64))
