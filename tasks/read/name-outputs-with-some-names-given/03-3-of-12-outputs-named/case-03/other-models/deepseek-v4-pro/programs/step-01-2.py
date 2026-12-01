# WHY: Check available arrays and their shapes.
import numpy as np

# Try to access W
try:
    print(type(W))
    print(W.keys() if hasattr(W, 'keys') else dir(W))
except NameError:
    print("W not defined, trying to load from /work/weights.npz or similar")
    import os
    print(os.listdir('/work'))
