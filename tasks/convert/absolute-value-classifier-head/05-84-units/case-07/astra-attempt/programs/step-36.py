# WHY: Prepare inputs for comparison with an already-built alternative; this
# only selects supplied vectors and does not evaluate or modify either network.
import numpy as np
F=np.load("/work/source_arrays.npz"); order=np.load("/work/evaluation_order.npy")
np.save("/work/alternative_0.npy",F["calibration"][order[80:96]])
np.save("/work/alternative_1.npy",F["calibration"][order[96:112]])
