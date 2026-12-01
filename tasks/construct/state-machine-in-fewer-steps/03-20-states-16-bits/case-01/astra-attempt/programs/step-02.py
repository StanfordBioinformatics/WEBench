# WHY: Inspect program weights and numerical conditioning to choose a stable algebraic compilation.
import numpy as np

A = {k: np.asarray(v) for k, v in W.items()}
for k, v in A.items():
    print(k, "shape", v.shape, "dtype", v.dtype,
          "min", float(v.min()), "max", float(v.max()))
for k in ("transition_zero", "transition_one"):
    t = A[k]
    print(k, "binary:", bool(np.all((t == 0) | (t == 1))),
          "one-hot rows:", bool(np.all(t.sum(axis=1) == 1)))
print("initial one-hot:",
      bool(np.all((A["initial"] == 0) | (A["initial"] == 1))
           and A["initial"].sum() == 1))
print("accept binary:", bool(np.all((A["accept"] == 0) | (A["accept"] == 1))))
E = A["encoding"]
print("encoding condition number:", np.linalg.cond(E))
print("encoding max row absolute sum:", np.linalg.norm(E, np.inf))
print("offset max absolute value:", np.max(np.abs(A["offset"])))
print("public archive keys:", np.load("/work/_public.npz").files)
