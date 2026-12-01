# WHY: Encode the relabelling inferred from the two weight-only diagnostics.
import numpy as np
labels = np.array([6, 1, 1, 6, 4, 5, 6, 1, 1, 6, 10, 11])
M = np.eye(12, dtype=np.float64)[labels]
np.savez("/work/answer.npz", M=M)
print("Training labels by original breed:", labels.tolist())
print("M dtype:", M.dtype, "shape:", M.shape)
