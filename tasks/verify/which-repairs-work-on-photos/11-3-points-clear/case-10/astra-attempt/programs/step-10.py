# WHY: Verdict construction—save the weight-based estimates in the required schema.
import numpy as np
accept = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 1], dtype=np.float64)
np.savez("/work/answer.npz", accept=accept)
print("accept:", accept)
print("Basis: weight-edit ranks, shared scaling, bias shifts, and class-row mixing.")
print("No networks were run; hidden-photo gate results remain unverified.")
