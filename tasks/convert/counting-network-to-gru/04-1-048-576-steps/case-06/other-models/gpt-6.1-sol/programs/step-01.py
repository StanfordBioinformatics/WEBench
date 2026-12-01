# WHY: Inspect the supplied weight arrays and their sparsity; this does not run a network.
import numpy as np, os
print("W object:", type(W))
if isinstance(W, dict):
    print({k: (v.shape, v.dtype) for k,v in W.items()})
    np.savez('/work/source_weights.npz', **W)
else:
    print("available names", [(k, type(v).__name__, getattr(v,'shape',None)) for k,v in globals().copy().items() if k in ['W','U','b','V','c']])
    print("work files", os.listdir('/work'))
