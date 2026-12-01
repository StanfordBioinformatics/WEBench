# WHY: Inspect the given finite-state program and affine encoding using only
# supplied weights, to select and numerically bound an algebraic compilation.
import numpy as np
with np.load("/work/_public.npz", allow_pickle=False) as f:
    print("Keys:", f.files)
    for k in f.files:
        a = f[k]
        print(k, "shape", a.shape, "dtype", a.dtype,
              "min", a.min(), "max", a.max())
    T0 = f["transition_zero"]
    T1 = f["transition_one"]
    s = f["initial"]
    accept = f["accept"]
    E = f["encoding"]
    o = f["offset"]
    for name, T in [("zero", T0), ("one", T1)]:
        print(name, "destinations:", T.argmax(axis=1))
        print(name, "one-hot rows:",
              np.all((T == 0) | (T == 1)) and np.all(T.sum(axis=1) == 1))
    print("Initial:", s)
    print("Accept:", accept)
    print("Encoding singular values:", np.linalg.svd(E, compute_uv=False))
    print("Encoding condition number:", np.linalg.cond(E))
    print("Encoding:\n", E)
    print("Offset:", o)
