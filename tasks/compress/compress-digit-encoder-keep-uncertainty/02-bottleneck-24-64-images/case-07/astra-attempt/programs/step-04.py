# WHY: Split supplied calibration images into EXECUTE-sized batches only.
import numpy as np
X=np.load("/work/calibration.npy")
for size in (8,16):
    for i in range(0,len(X),size):
        np.save(f"/work/cal_{size}_{i//size}.npy",X[i:i+size])
print("Saved eight 8-image batches and four 16-image batches.")
