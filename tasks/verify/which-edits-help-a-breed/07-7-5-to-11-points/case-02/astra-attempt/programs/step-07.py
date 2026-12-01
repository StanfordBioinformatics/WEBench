# WHY: Save the verdicts inferred from the weight-only rank and alignment analysis.
import numpy as np
raises = np.array([1,1,0,1,1,1,1,0,0,1], dtype=np.float64)
np.savez("/work/answer.npz", raises=raises)
with np.load("/work/answer.npz") as z:
    print("keys:", z.files)
    print("raises:", z["raises"])
    print("shape:", z["raises"].shape, "dtype:", z["raises"].dtype)
