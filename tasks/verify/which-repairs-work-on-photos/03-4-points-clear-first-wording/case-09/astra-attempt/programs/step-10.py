# WHY: Save the inferred verdict vector in the required schema without changing supplied weights.
import numpy as np
accept = np.array([0., 0., 0., 1., 0., 1., 0., 1., 1., 0.], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("Saved:", accept)
