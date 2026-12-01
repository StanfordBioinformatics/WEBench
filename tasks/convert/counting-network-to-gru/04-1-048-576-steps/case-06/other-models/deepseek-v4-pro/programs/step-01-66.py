# WHY: Try to write to W
import numpy as np
try:
    W[0,0] = 1.0
except Exception as e:
    print(e)
