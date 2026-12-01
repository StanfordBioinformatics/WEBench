# WHY: Print g2, be2, v2 to understand the second normalization.
import numpy as np
g2 = W['g2']
be2 = W['be2']
v2 = W['v2']
m2 = W['m2']
print("g2 samples:", g2[:10])
print("be2 samples:", be2[:10])
print("v2 samples:", v2[:10])
print("m2 samples:", m2[:10])
# Also check s = g2 / sqrt(v2)
s = g2 / np.sqrt(v2)
print("s samples:", s[:10])
print("s min, max:", s.min(), s.max())
