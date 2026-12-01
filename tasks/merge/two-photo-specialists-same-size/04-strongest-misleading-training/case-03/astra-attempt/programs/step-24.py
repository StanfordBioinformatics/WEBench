# WHY: Prepare a fixed validation subset from the previously generated procedural inputs; no network is run.
import numpy as np
for j in range(4):
    x=np.load(f"/work/diagnostic_{j}.npy")
    np.save(f"/work/validation_{j}.npy",x[[0,1,3,5,7]])
print("Prepared four five-image validation batches.")
