# WHY: Diagnose the source arrays to get real values
import numpy as np

# Check array interface
print("W array interface:", W.__array_interface__)
# Try to get the data buffer
buf = W.data
...
