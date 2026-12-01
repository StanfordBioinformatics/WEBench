# WHY: Encode the relabelling inferred from the output-head weight statistics.
import numpy as np
labels = np.array([7, 5, 5, 7, 4, 5, 7, 7, 4, 4, 4, 5])
M = np.zeros((12, 12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("Saved /work/answer.npz")
