# WHY: Check access to W and print available arrays
import numpy as np
print("W type:", type(W))
print("W attributes:", [a for a in dir(W) if not a.startswith('_')])
# Try to get fc2_w
print("fc2_w shape:", W.fc2_w.shape)
