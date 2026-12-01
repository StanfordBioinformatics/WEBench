# WHY: Inspect supplied weight tensors to identify exact structural sharing and derive an algebraic merge.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=160)
print("Available arrays:", list(W.keys()))
for name in ["selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"]:
    print(name, "\n", np.asarray(W[name]))
