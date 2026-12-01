# WHY: Save the inferred verdict vector in the required submission schema.
import numpy as np
raises = np.array([0,0,0,1,0,1,0,0,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
with np.load("/work/answer.npz") as z:
    assert z.files == ["raises"]
    assert z["raises"].shape == (10,)
    assert z["raises"].dtype == np.float64
    assert np.all(np.isin(z["raises"], [0.0, 1.0]))
print(raises)
