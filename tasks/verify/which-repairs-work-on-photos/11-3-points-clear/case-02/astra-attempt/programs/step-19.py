# WHY: Write the inferred verdict vector in the required format; this does not modify any supplied weight.
import numpy as np
accept = np.array([0, 1, 0, 1, 1, 0, 1, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
with np.load("/work/answer.npz") as z:
    assert z.files == ["accept"]
    assert z["accept"].shape == (10,)
    assert z["accept"].dtype == np.float64
    assert np.all((z["accept"] == 0.0) | (z["accept"] == 1.0))
    print(z["accept"])
