# WHY: Save the ten verdicts inferred from the consistent weight-only alignment diagnostics.
import numpy as np
raises=np.array([0,1,1,1,0,1,1,0,1,0],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
