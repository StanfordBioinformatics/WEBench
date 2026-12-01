# WHY: Examine the environment and available weight arrays
import numpy as np
print("Globals:", [k for k in dir() if not k.startswith('_')])
try:
    import W
    print("W imported")
except:
    pass
# If W is a module or object, list its contents
# Try to access W as a variable
try:
    print(type(W))
    print(dir(W))
except NameError:
    print("W not defined")
# Check if there's a dictionary of weights
try:
    print(weights)
except:
    pass
