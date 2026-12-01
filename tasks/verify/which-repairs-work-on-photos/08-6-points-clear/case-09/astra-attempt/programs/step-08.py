# WHY: Write the required verdict vector from the weight-only comparisons; no supplied weights are changed.
import numpy as np
accept = np.array([0, 0, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
with np.load("/work/answer.npz") as f:
    assert f.files == ["accept"]
    assert f["accept"].shape == (10,)
    assert f["accept"].dtype == np.float64
    assert np.all((f["accept"] == 0) | (f["accept"] == 1))
    print("accept =", f["accept"])
