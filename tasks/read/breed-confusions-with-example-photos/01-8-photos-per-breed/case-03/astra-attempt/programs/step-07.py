# WHY: Prepare a fixed horizontal-flip diagnostic for all supplied photographs, without evaluating a network.
import numpy as np

photos = np.asarray(W["photos"], dtype=np.float32)
flipped = photos[:, :, :, ::-1].copy()
for k in range(4):
    path = f"/work/flipped_batch{k}.npy"
    np.save(path, flipped[16*k:16*(k+1)])
    print(path)
