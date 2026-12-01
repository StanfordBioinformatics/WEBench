# WHY: Encode the class-to-training-label mapping inferred from output-head weight statistics.
import numpy as np
labels = np.array([6, 1, 1, 11, 11, 6, 6, 1, 11, 6, 1, 11])
M = np.eye(12, dtype=np.float64)[labels]
np.savez("/work/answer.npz", M=M)
print("Training labels by original unit:", labels.tolist())
print("Saved /work/answer.npz")
