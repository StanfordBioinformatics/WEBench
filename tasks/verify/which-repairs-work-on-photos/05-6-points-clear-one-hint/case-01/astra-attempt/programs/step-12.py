# WHY: Save the verdicts inferred from the weight-only diagnostics in the required schema.
import numpy as np
accept = np.array([0, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
with np.load("/work/answer.npz") as result:
    assert result.files == ["accept"]
    assert result["accept"].shape == (10,)
    assert result["accept"].dtype == np.float64
    assert np.all(np.isin(result["accept"], [0.0, 1.0]))
    print("accept:", result["accept"])
