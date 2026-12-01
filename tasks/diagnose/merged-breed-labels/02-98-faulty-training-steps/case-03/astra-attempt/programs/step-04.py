# WHY: Encode the inferred three group merges in the required class-to-training-label matrix.
import numpy as np
import os
labels = np.array([6, 6, 7, 6, 5, 5, 6, 7, 7, 5, 7, 5])
M = np.zeros((12,12), dtype=np.float64)
M[np.arange(12), labels] = 1.0
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", M=M)
print("Training labels by original class:", labels.tolist())
print("Saved /work/answer.npz")
