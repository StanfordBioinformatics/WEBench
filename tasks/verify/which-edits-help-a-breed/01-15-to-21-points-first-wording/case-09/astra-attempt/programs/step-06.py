# WHY: Save the ten verdicts inferred from the weight-only rank and alignment checks.
import numpy as np
raises=np.array([0,0,0,1,1,0,1,1,0,1],dtype=np.float64)
np.savez("/work/answer.npz",raises=raises)
print("Saved /work/answer.npz:",raises)
