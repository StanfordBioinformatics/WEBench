# WHY: Inspect the structure of the saved EXECUTE outputs (per-network arrays).
import numpy as np
o = np.load("/work/execute_1_outputs.npy", allow_pickle=True)
for i in range(len(o)):
    a = np.asarray(o[i])
    print(i, a.shape, a.dtype)
