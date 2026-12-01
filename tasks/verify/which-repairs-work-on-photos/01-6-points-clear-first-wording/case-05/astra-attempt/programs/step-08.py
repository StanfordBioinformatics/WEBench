# WHY: Save the inferred verdict vector from the weight-structure analyses; no networks were evaluated.
import numpy as np
accept = np.array([0., 0., 0., 0., 1., 1., 0., 0., 1., 0.], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print(accept)
