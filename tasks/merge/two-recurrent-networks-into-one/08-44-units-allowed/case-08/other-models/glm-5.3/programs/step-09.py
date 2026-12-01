# WHY: identify how the source weight arrays are exposed in the sandbox
import numpy as np
print(type(W))
print(W.keys() if hasattr(W, 'keys') else 'no keys')
