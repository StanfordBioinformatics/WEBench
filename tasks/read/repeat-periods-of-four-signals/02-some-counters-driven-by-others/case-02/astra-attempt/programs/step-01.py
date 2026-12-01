# WHY: Inspect the supplied arrays to identify the hand-built recurrence mechanisms.
import numpy as np
print("W container type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0"]:
        a = np.asarray(W[name])
        print(name, a.shape)
        print(np.array2string(a, precision=17, suppress_small=False, max_line_width=240))
else:
    print("Available names:", [k for k in globals() if not k.startswith("_")])
    print(W)
