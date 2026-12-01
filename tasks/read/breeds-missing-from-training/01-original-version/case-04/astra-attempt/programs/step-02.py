# WHY: Examine weight structure and test whether NumPy can reproduce PyTorch's initialization RNG; no network is evaluated.
import numpy as np
import importlib.util
for k in range(1, 7):
    a = np.asarray(W[f"conv{k}_w"])
    z = a.reshape(a.shape[0], -1)
    n = np.linalg.norm(z, axis=1)
    print(f"conv{k}: row norms quantiles", np.quantile(n, [0,.1,.5,.9,1]))
    print("  normalized fourth moments",
          np.quantile(np.mean((z / np.sqrt(np.mean(z*z, axis=1, keepdims=True)))**4, axis=1),
                      [0,.25,.5,.75,1]))
spec = importlib.util.find_spec("torch")
print("torch available:", spec is not None)
if spec is not None:
    import torch
    g = torch.Generator().manual_seed(123)
    t = torch.rand(12, generator=g).numpy()
    r = np.random.RandomState(123).randint(0, 2**32, size=12, dtype=np.uint32)
    u = (r & np.uint32(2**24-1)).astype(np.float64) / 2**24
    print("torch random:", t)
    print("numpy MT low24:", u)
    print("equal:", np.array_equal(t, u))
