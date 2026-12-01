# WHY: Re-check shapes one by one; the previous combined print looked inconsistent with
# the task statement (fc2_b should be 20, not 10).
import numpy as np

def find(name):
    obj = globals().get("W")
    if obj is not None:
        try:
            v = obj[name] if not hasattr(obj, "shape") else None
            if v is not None:
                return np.asarray(v, dtype=np.float64)
        except Exception:
            pass
        try:
            return np.asarray(getattr(obj, name), dtype=np.float64)
        except Exception:
            pass
    if name in globals():
        return np.asarray(globals()[name], dtype=np.float64)
    raise KeyError(name)

for n in ["fc2_w", "fc2_b", "fc1_w", "fc1_b", "attn_q", "conv6_w", "conv1_b"]:
    a = find(n)
    print(n, a.shape, a.dtype, "min %.4f max %.4f" % (a.min(), a.max()))
