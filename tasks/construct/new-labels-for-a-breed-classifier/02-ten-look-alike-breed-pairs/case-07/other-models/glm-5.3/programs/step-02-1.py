# WHY: Discover how the preloaded weight arrays are exposed in the sandbox and print
# compact shape/dtype info for fc2_w/fc2_b plus basic statistics I need for the design.
import numpy as np

names = ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
         "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b"]

def find(name):
    for scope in ("W",):
        obj = globals().get(scope)
        if obj is None:
            continue
        try:
            v = obj[name] if not hasattr(obj, "shape") else None
        except Exception:
            v = None
        if v is not None:
            return np.asarray(v, dtype=np.float64)
        try:
            return np.asarray(getattr(obj, name), dtype=np.float64)
        except Exception:
            pass
    if name in globals():
        return np.asarray(globals()[name], dtype=np.float64)
    raise KeyError(name)

info = {}
for n in names:
    try:
        a = find(n)
        info[n] = a.shape
    except Exception as e:
        info[n] = "ERR:%s" % type(e).__name__
print("found:", {k: v for k, v in info.items() if k in ("fc2_w","fc2_b","fc1_w")})
print("all:", info)

fc2_w = find("fc2_w"); fc2_b = find("fc2_b")
print("fc2_w", fc2_w.shape, "norms:", np.round(np.linalg.norm(fc2_w, axis=1), 2).tolist())
print("fc2_b:", np.round(fc2_b, 2).tolist())
