# WHY: Explore the environment and find the weights arrays.
import numpy as np
import sys

# Check if W is defined
try:
    print("W type:", type(W))
    print("W attributes:", [a for a in dir(W) if not a.startswith('_')])
except NameError:
    print("W not in global namespace")
    # Maybe they are loaded as separate variables? Let's check globals
    for name in list(globals().keys()):
        if 'W' in name or 'b' in name or 'A_' in name or 'B_' in name:
            print(name, type(globals()[name]))
    # Also check if there is a file
    import os
    print("Files in /work:", os.listdir('/work'))
