# WHY: Prepare a fixed label-preserving transformation for robustness measurements in EXECUTE.
import numpy as np
photos = np.asarray(W["photos"])
for k in range(4):
    np.save(f"/work/flipped_{k}.npy", photos[16*k:16*(k+1), :, :, ::-1].copy())
print("Saved horizontal flips of all 64 supplied photographs.")
