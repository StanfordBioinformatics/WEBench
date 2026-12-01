# WHY: Prepare input-only robustness probes for comparing the existing candidates; no network is run.
import numpy as np
from scipy.ndimage import shift, uniform_filter
import shutil

X = np.load("/work/source_arrays.npz")["X_cal"].reshape(-1,8,8)
rng = np.random.default_rng(20260719)
probes, kinds, indices = [], [], []
directions = [(-.25,0),(.25,0),(0,-.25),(0,.25)]

# Alternate two fixed probe families: quarter-pixel shifts and small stroke-local noise.
for j in range(40):
    i = (17*j + 3) % 64
    y = shift(X[i], directions[j % 4], order=1, mode="constant",
              cval=0.0, prefilter=False)
    probes.append(np.clip(np.round(16*y)/16, 0, 1).ravel())
    kinds.append("quarter_pixel_shift")
    indices.append(i)

    i = (19*j + 11) % 64
    # Noise is localized to the digit and its immediate neighborhood.
    envelope = np.sqrt(np.clip(3*uniform_filter(X[i], size=3, mode="constant"), 0, 1))
    y = X[i] + .08 * envelope * rng.standard_normal((8,8))
    probes.append(np.clip(np.round(16*y)/16, 0, 1).ravel())
    kinds.append("stroke_local_noise")
    indices.append(i)

probes = np.asarray(probes, dtype=np.float64)
np.savez("/work/probe_metadata.npz", inputs=probes, kinds=np.array(kinds),
         calibration_indices=np.array(indices))
for i in range(5):
    np.save(f"/work/probe_{i}.npy", probes[16*i:16*(i+1)])
# Provisional valid submission; the final choice will be among unchanged candidate files.
shutil.copyfile("/work/reg_head.npz", "/work/answer.npz")
print("Prepared", len(probes), "input-only probes; five batches of 16.")
