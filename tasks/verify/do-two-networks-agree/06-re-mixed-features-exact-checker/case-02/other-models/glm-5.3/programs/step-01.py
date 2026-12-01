# WHY: inspect the available weight tensors and basic structure without evaluating the network
import numpy as np, os
print("cwd", os.getcwd())
for name in sorted(globals()):
    v = globals()[name]
    if isinstance(v, np.ndarray):
        print(name, v.shape, v.dtype)
print("---- variables matching A_/B_ ----")
for name in sorted(globals()):
    if name.startswith(("A_","B_")):
        v = globals()[name]
        if isinstance(v, np.ndarray):
            print(name, v.shape, "min",v.min(),"max",v.max(),"nnz",np.count_nonzero(v))
