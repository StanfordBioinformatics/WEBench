# WHY: Prepare initial states for EXECUTE using the stated phase transformation.
# No states are advanced and no network outputs are computed.
import numpy as np

source = np.load("/work/source_copy.npz")
target = np.load("/work/answer.npz")

source_inputs = np.stack([source["h0"], source["h0"]]).copy()
source_inputs[1, 0] = 160       # A clock phase 5
source_inputs[1, 9] = 2        # normalized divide-by-5 count 4
source_inputs[1, 13] = 1.25    # normalized divide-by-6 count 5

target_inputs = np.zeros((2, 16), dtype=np.float64)
target_inputs[0, :8] = target["h0"]
target_inputs[1, :8] = [49, 0, 4, 0, 6, 0, 5, 0]

np.save("/work/source_inputs.npy", source_inputs)
np.save("/work/target_inputs.npy", target_inputs)
print("Source starts:\n", source_inputs)
print("Corresponding target starts:\n", target_inputs)
