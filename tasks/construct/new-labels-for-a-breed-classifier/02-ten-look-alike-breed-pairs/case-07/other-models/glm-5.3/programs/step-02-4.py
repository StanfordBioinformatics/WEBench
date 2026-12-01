# WHY: Construct the output layer with the sum rule: class c = breeds {u1,u2}, so
# new row c = fc2_w[u1] + fc2_w[u2], bias = fc2_b[u1] + fc2_b[u2]. This makes
# new_logit_c = l_{u1} + l_{u2} (sum of the two source breed logits), a linear-in-h
# approximation of logsumexp(l_{u1}, l_{u2}) ~ log P(class c). Also save copies of the
# source head weights for later blocks and print compact diagnostics (norms,
# within-pair cosines, checksum).
import numpy as np, hashlib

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

fc2_w = find("fc2_w"); fc2_b = find("fc2_b")
np.save("/work/fc2_w.npy", fc2_w); np.save("/work/fc2_b.npy", fc2_b)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
A_w = np.stack([fc2_w[a] + fc2_b[a]*0 + fc2_w[b] for a, b in pairs])  # rows = w_a + w_b
A_b = np.stack([fc2_b[a] + fc2_b[b] for a, b in pairs])
np.savez("/work/answer.npz", new_fc2_w=A_w, new_fc2_b=A_b)

n = np.linalg.norm(fc2_w, axis=1)
C = (fc2_w @ fc2_w.T) / np.outer(n, n)
within = [round(float(C[a, b]), 3) for a, b in pairs]
off = C[np.triu_indices(20, 1)]
other = [round(float(x), 3) for x in [off.mean(), off.max()]]

d = np.load("/work/answer.npz")
chk = hashlib.md5(np.concatenate([d["new_fc2_w"].ravel(), d["new_fc2_b"].ravel()]).tobytes()).hexdigest()[:10]
print("rownorms:", np.round(np.linalg.norm(A_w, axis=1), 2).tolist())
print("within-pair cos:", within, "| cross mean/max:", other)
print("finite:", bool(np.all(np.isfinite(A_w)) and np.all(np.isfinite(A_b))),
      "| max|w|:", round(float(np.abs(A_w).max()), 3), "| chk:", chk,
      "| keys:", sorted(d.files), "| shapes:", d["new_fc2_w"].shape, d["new_fc2_b"].shape)
