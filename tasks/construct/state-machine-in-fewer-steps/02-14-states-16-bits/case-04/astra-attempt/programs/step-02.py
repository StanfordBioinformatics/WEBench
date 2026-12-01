# WHY: Inspect supplied weights and encoding conditioning; no network is run.
import numpy as np
p = np.load("/work/_public.npz", allow_pickle=False)
print("keys:", p.files)
for name in p.files:
    a = p[name]
    print(name, a.shape, a.dtype)
    if a.size <= 256:
        print(a)
if "encoding" in p.files:
    e = p["encoding"]
    print("encoding rank:", np.linalg.matrix_rank(e))
    print("encoding condition:", np.linalg.cond(e))
