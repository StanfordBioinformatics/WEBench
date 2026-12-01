# WHY: Create a zero input and run the source on it to get h and logits.
import numpy as np
zero_input = np.zeros((1, 3*64*64), dtype=np.float32)
np.save('/work/zero_input.npy', zero_input)
print("Saved zero input")
