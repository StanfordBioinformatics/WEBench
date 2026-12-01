# WHY: Prepare disjoint eight-vector batches for paired EXECUTE validation; this only copies supplied inputs.
import numpy as np
D=np.load("/work/source_arrays.npz")
order=np.load("/work/test_order.npy")
for k in range(42):
    np.save(f"/work/validation_{k:02}.npy",D["calibration"][order[32+8*k:40+8*k]])
print("Prepared 42 disjoint batches, excluding the 32 previously tested vectors.")
