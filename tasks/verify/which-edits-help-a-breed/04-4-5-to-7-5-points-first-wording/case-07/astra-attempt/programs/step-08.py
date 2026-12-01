# WHY: Save the verdicts inferred from the paired-row and class-support weight analyses; no network weights are changed.
import numpy as np
raises=np.array([1,0,0,1,1,1,0,1,1,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
with np.load("/work/answer.npz") as z:
    assert z.files == ["raises"]
    assert z["raises"].shape == (10,)
    assert z["raises"].dtype == np.float64
    assert np.all(np.isin(z["raises"],[0.0,1.0]))
    print("Saved:",z["raises"].tolist())
