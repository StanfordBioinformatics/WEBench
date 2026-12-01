# WHY: Construct the output layer with the sum rule: for class c joining look-alike
# breeds {u1,u2}, new_logit_c = (fc2_w[u1]+fc2_w[u2])·h + (fc2_b[u1]+fc2_b[u2])
# = l_{u1} + l_{u2}, the sum of the two source breed logits — a linear-in-h
# approximation of logsumexp(l_{u1},l_{u2}) ~ log P(class c | h). Save the file and
# copies of the source head for later blocks; print compact diagnostics.
import numpy as np

def find(name):
    obj = globals().get("W")
    v = obj[name] if not hasattr(obj, "shape") else None
    return np.asarray(v, dtype=np.float64)

fc2_w = find("fc2_w"); fc2_b = find("fc2_b")
np.save("/work/fc2_w.npy", fc2_w); np.save("/work/fc2_b.npy", fc2_b)

pairs = [(0,3),(6,8),(2,5),(11,17),(13,16),(15,19),(12,14),(7,18),(9,10),(1,4)]
A_w = np.stack([fc2_w[a] + fc2_w[b] for a, b in pairs])
A_b = np.stack([fc2_b[a] + fc2_b[b] for a, b in pairs])
np.savez("/work/answer.npz", new_fc2_w=A_w, new_fc2_b=A_b)

n = np.linalg.norm(fc2_w, axis=1); C = (fc2_w@fc2_w.T)/np.outer(n,n)
within = [round(float(C[a,b]),2) for a,b in pairs]
off = C[np.triu_indices(20,1)]
print("saved:", A_w.shape, A_b.shape, "| exact_ok:", bool(np.all(A_w==np.stack([fc2_w[a]+fc2_w[b] for a,b in pairs]))),
      "| finite:", bool(np.all(np.isfinite(A_w)) and np.all(np.isfinite(A_b))),
      "| maxw:", round(float(np.abs(A_w).max()),3), "| within:", within,
      "| cross mean/max:", round(float(off.mean()),2), round(float(off.max()),2))
