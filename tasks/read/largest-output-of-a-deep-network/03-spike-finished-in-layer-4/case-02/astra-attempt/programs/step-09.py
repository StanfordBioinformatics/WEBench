# WHY: Write the certified LP answer without modifying any network weights or evaluating the network.
import numpy as np
import pickle

candidate = np.load("/work/region_candidate.npz")
maximiser = np.array(candidate["maximiser"], dtype=np.float64)
maximum = np.array(candidate["maximum"], dtype=np.float64)
with open("/work/global_certificate.pkl", "rb") as f:
    proof = pickle.load(f)
assert not proof["unresolved"]
assert float(proof["global_upper"] - proof["exact_lower"]) < 1e-7
assert maximiser.shape == (12,) and maximum.shape == (1,)
assert np.all(np.isfinite(maximiser)) and np.all(np.abs(maximiser) <= 1)
assert np.all(np.isfinite(maximum))
np.savez("/work/answer.npz", maximiser=maximiser, maximum=maximum)
print("maximiser:", maximiser.tolist())
print("maximum:", maximum.tolist())
