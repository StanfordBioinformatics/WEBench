# WHY: Save verdicts inferred from the weight-only support-structure analysis.
import numpy as np
from pathlib import Path
raises=np.array([1,1,1,1,0,1,0,0,1,0],dtype=np.float64)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
print("Shape:",raises.shape,"dtype:",raises.dtype)
