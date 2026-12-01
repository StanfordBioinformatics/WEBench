# WHY: Split the previously fixed probe set into EXECUTE-sized batches; no new designs or fitting.
import numpy as np
a=np.load("/work/fixed_portraits.npy")
for start in [16,32,48]:
    fn=f"/work/portraits_{start}_{start+16}.npy"
    np.save(fn,a[start:start+16])
    print(fn)
print("Pass 1 stored arrays:",np.load("/work/pass_1.npz").files)
