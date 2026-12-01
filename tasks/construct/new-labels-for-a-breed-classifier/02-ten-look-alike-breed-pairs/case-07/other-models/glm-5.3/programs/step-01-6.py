# WHY: Inspect the object array and verify candidate outputs against sums of the
# source logits numerically.
import numpy as np

out = np.load('/work/execute_1_outputs.npy', allow_pickle=True)
print(type(out[0]))
print(repr(out[0])[:800])
