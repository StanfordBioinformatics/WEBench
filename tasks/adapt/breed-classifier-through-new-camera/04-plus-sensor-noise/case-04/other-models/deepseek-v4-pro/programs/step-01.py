# WHY: Explore the environment and load the arrays to understand the camera and source network.
import numpy as np
import sys

# List global variables
g = globals()
print("Globals:", [k for k in g.keys() if not k.startswith('_')])

# Try to see W
try:
    print("W type:", type(W))
    if isinstance(W, dict):
        print("W keys:", W.keys())
    else:
        print(dir(W))
except NameError:
    print("W not defined")
