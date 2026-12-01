# WHY: Inspect the available weights and their properties.
import numpy as np
# Check if W exists as a global variable
if 'W' in dir():
    print("W found, keys:", list(W.keys()))
    for k in W:
        print(k, W[k].shape, W[k].dtype)
else:
    print("W not in globals, checking locals...")
    print(locals().keys())
    # Try to load from file?
    import os
    files = os.listdir('/work')
    print("Files in /work:", files)
