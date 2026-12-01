# WHY: Discover how the preloaded weight arrays are exposed and print one compact
# line with the shapes and basic stats of the head weights needed for the design.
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

parts = []
for n in ["fc2_w","fc2_b","fc1_w","fc1_b","attn_q"]:
    a = find(n)
    parts.append("%s%s[%.3f,%.3f]" % (n, a.shape, float(np.min(a)), float(np.max(a))))
print(";".join(parts))
