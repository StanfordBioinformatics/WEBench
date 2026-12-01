# WHY: Inspect supplied array shapes and weight-only spectral structure.
import numpy as np
from collections.abc import Mapping
print(type(W))
if isinstance(W, Mapping):
    print({k: (v.shape, str(v.dtype)) for k,v in W.items()})
    np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
else:
    print("W is not a mapping")
