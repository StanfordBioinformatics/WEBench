# WHY: Save the inferred verdict vector in the required format; this is not a claim of empirical verification.
import numpy as np
accept = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("Saved /work/answer.npz")
