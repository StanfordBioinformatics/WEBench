# WHY: Inspect the environment and load weights to check basic properties.
import numpy as np

# The weights are provided in a variable `W`. Let's see its type and keys.
try:
    print("W type:", type(W))
    if isinstance(W, dict):
        print("W keys:", list(W.keys()))
    else:
        print("W dir:", [a for a in dir(W) if not a.startswith('_')])
except NameError:
    print("W not defined, trying globals...")
    print([k for k in globals() if 'W' in k or 'b' in k or 'A_' in k or 'B_' in k])
