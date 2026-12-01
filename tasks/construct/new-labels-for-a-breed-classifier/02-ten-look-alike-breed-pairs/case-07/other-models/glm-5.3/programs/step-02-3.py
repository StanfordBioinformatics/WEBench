# WHY: Build a single compact status string to avoid output truncation.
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

lines = []
for n in ["fc2_w","fc2_b","fc1_w","fc1_b","attn_q","conv6_w","conv6_b","conv1_b"]:
    a = find(n)
    lines.append("%s:%s|%.3f,%.3f" % (n, a.shape, float(np.min(a)), float(np.max(a))))
print(";".join(lines))
