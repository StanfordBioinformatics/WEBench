# WHY: Inspect the supplied arrays and encoding conditioning without evaluating a network.
import numpy as np
import os

print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
        names = ["transition_zero", "transition_one", "initial", "accept", "encoding", "offset"]
        if all(name in W for name in names):
            arrays = {name: np.asarray(W[name]) for name in names}
            np.savez("/work/source.npz", **arrays)
            for name, arr in arrays.items():
                print(name, arr.shape, arr.dtype)
            print("encoding singular values:", np.linalg.svd(arrays["encoding"], compute_uv=False))
            print("transition_zero successors:", np.argmax(arrays["transition_zero"], axis=1))
            print("transition_one successors:", np.argmax(arrays["transition_one"], axis=1))
            print("initial:", arrays["initial"])
            print("accept:", arrays["accept"])
            print("offset:", arrays["offset"])
print("/work files:", os.listdir("/work"))
