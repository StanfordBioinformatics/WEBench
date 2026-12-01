# WHY: Run answer_combined, answer_Ainv, answer_svd2 on all-zero input and rand8 to evaluate.
# First, save all-zero input as a single input file.
import numpy as np
zero_input = np.zeros((1, 3, 64, 64), dtype=np.float64)
np.save('/work/zero_input.npy', zero_input)
print("Saved zero_input")
