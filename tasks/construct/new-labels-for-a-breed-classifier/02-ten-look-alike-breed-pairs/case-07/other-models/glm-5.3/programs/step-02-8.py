# WHY: Verify the candidate reproduces pair sums of source logits on all inputs
# (consistency of the runner with my construction) and compare its decisions with the
# class of the source's argmax breed. Compact output.
import numpy as np
src = np.load("/work/execute_1_outputs.npy", allow_pickle=True)
print("type:", type(src), getattr(src, "shape", None))
o = src
try:
    print("elem0:", type(o[0]), np.asarray(o[0]).shape)
except Exception as e:
    print("err", e)
