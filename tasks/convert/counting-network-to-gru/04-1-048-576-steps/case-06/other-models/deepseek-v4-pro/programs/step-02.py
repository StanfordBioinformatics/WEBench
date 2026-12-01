# WHY: Diagnose the source arrays to get real values
import numpy as np

# Check array interface
print("W array interface:", W.__array_interface__)
# Try to get the data buffer
buf = W.data
print("buffer size:", len(buf))
# Convert buffer to float64 array
raw = np.frombuffer(buf, dtype=np.float64)
print("raw shape:", raw.shape)
print("raw min/max:", raw.min(), raw.max())
print("raw first 20:", raw[:20])
# Check if raw matches W's min/max
print("W min/max:", W.min(), W.max())
# Compare element-wise
print("All close?", np.allclose(raw, W.ravel()))
