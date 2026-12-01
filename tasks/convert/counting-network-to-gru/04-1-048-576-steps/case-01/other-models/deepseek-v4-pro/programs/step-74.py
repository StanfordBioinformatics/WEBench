# WHY: Save preloaded source arrays to /work/source.npz for later use
import numpy as np
# The preloaded arrays should be in global scope; let's save them
np.savez('/work/source.npz', W=W, U=U, b=b, V=V, c=c)
print("Saved source.npz")
