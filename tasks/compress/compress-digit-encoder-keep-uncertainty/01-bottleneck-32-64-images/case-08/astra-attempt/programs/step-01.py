# WHY: Inspect the supplied arrays and weight spectra without evaluating any network.
import numpy as np, os
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
    for k, v in arrays.items():
        print(k, v.shape, v.dtype, "norm", np.linalg.norm(v), "range", (v.min(), v.max()))
    np.savez("/work/source_arrays.npz", **arrays)
    s = np.linalg.svd(arrays["W"], compute_uv=False)
    print("W singular values:", s)
    X = arrays["X_cal"]
    mean = X.mean(axis=0)
    C = X.T @ X / len(X)
    print("Input second-moment eigenvalues:", np.linalg.eigvalsh(C)[::-1])
    print("Input mean image:\n", mean.reshape(8, 8))
    np.save("/work/cal.npy", X)
else:
    print("Available array names:", [k for k,v in globals().copy().items() if isinstance(v,np.ndarray)])
print("Files:", os.listdir("/work"))
