# WHY: Freeze the analytically selected factors and prepare supplied calibration batches for EXECUTE.
import numpy as np
import shutil
s = np.load("/work/source_arrays.npz")
shutil.copyfile("/work/head_balanced.npz", "/work/answer.npz")
for j in range(8):
    np.save(f"/work/cal_batch_{j}.npy", s["X_cal"][8*j:8*j+8])
f = np.load("/work/answer.npz")
print("Selected: head_balanced, rank budget 32")
print("U:", f["U"].shape, f["U"].dtype)
print("V:", f["V"].shape, f["V"].dtype)
