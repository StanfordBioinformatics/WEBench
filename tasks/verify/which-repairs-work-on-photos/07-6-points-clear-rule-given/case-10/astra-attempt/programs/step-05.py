# WHY: Save the verdict vector selected by the weight-only median-gap comparisons.
import numpy as np
z=np.load("/work/median_comparisons.npz")
accept=z["rowwise_signed_accept"].astype(np.float64)
assert np.array_equal(accept,z["rowwise_sizes_accept"])
assert np.array_equal(accept,z["full_output_edit_accept"])
assert accept.shape==(10,) and np.all((accept==0.) | (accept==1.))
np.savez("/work/answer.npz",accept=accept)
print("accept =",accept.tolist())
