# WHY: Save the inferred verdict vector in the required submission format.
import numpy as np
accept = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("accepted count:", int(accept.sum()))
