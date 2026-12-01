# WHY: Write explicit judgment probabilities for the inferred population mapping.
# These are beliefs about the hidden-set winners, not fitted network parameters
# or claims that augmented views are independent photographs.
import numpy as np
S = np.array([
    [.230,.005,.005,.130,.005,.540,.080,.005],
    [.005,.130,.015,.005,.790,.005,.005,.045],
    [.035,.220,.100,.035,.080,.015,.015,.500],
    [.420,.005,.005,.160,.005,.100,.300,.005],
    [.005,.160,.590,.005,.130,.005,.005,.100],
    [.035,.005,.005,.025,.005,.100,.820,.005],
    [.270,.005,.005,.390,.005,.250,.070,.005],
    [.005,.430,.370,.005,.060,.005,.005,.120],
], dtype=np.float64)
assert S.shape == (8,8)
assert np.isfinite(S).all() and (S >= 0).all()
assert (S.sum(axis=1) > 0).all()
np.savez("/work/answer.npz", S=S)
print("Predicted units:", S.argmax(axis=1).tolist())
print("Row sums:", S.sum(axis=1))
