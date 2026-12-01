# WHY: Construct the proposed algebraic certificate over the whole box; no point evaluations occur.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

def build(weights, verbose=True):
    width = 1 + 16 + 3*512
    low = np.zeros(width)
    high = np.zeros(width)
    low[0] = high[0] = 1.
    low[1:17], high[1:17] = -1., 1.
    previous = {}
    for n in ("A", "B"):
        previous[n] = np.zeros((16, width))
        previous[n][:, 1:17] = np.eye(16)
    cert = {}
    for n in ("A", "B"):
        for key, init in (("kind", 0), ("group", 0), ("scale", 1)):
            cert[n.lower()+"_"+key] = np.full((3, 256), float(init))
    saved = {}
    reps_all = []
    for l in range(1,4):
        reps = []
        current = {}
        for n in ("A", "B"):
            pre = weights[f"{n}_W{l}"] @ previous[n]
            pre[:,0] += weights[f"{n}_b{l}"]
            lo = np.maximum(pre,0) @ low + np.minimum(pre,0) @ high
            hi = np.maximum(pre,0) @ high + np.minimum(pre,0) @ low
            out = np.zeros_like(pre)
            for i, row in enumerate(pre):
                if hi[i] <= 0:
                    kind = 0
                elif lo[i] >= 0:
                    kind = 1
                    out[i] = row
                else:
                    kind = 2
                    # A power-of-two scale retains exact dyadic arithmetic.
                    m = np.max(np.abs(row))
                    scale = float(2.**np.floor(np.log2(m)))
                    normalized = row/scale
                    group = None
                    for k, rep in enumerate(reps):
                        if np.max(np.abs(normalized-rep)) <= 1e-11:
                            group = k
                            break
                    if group is None:
                        group = len(reps)
                        if group >= 512:
                            raise ValueError("too many groups")
                        reps.append(normalized.copy())
                        v = 17+(l-1)*512+group
                        bound = np.maximum(normalized,0) @ high + np.minimum(normalized,0) @ low
                        high[v] = max(0., bound)
                    cert[n.lower()+"_group"][l-1,i] = group
                    cert[n.lower()+"_scale"][l-1,i] = scale
                    out[i,17+(l-1)*512+group] = scale
                cert[n.lower()+"_kind"][l-1,i] = kind
            saved[f"{n}_pre{l}"] = pre
            saved[f"{n}_lo{l}"] = lo
            saved[f"{n}_hi{l}"] = hi
            saved[f"{n}_out{l}"] = out
            current[n] = out
            if verbose:
                print(n, "layer", l, "kinds", np.bincount(cert[n.lower()+"_kind"][l-1].astype(int), minlength=3),
                      "groups so far", len(reps))
        previous = current
        reps_all.append(np.array(reps))
        saved[f"reps{l}"] = np.array(reps)
    outputs = {}
    for n in ("A", "B"):
        outputs[n] = (weights[f"{n}_W4"] @ previous[n])[0]
        outputs[n][0] += weights[f"{n}_b4"][0]
        saved[f"{n}_output"] = outputs[n]
    saved["low"], saved["high"] = low, high
    diff = outputs["A"]-outputs["B"]
    if verbose:
        print("output coefficient max", np.max(np.abs(outputs["A"])))
        print("difference max", np.max(np.abs(diff)), "nonzeros", np.count_nonzero(diff))
        ids = np.flatnonzero(diff)
        print("difference terms", [(int(i),float(diff[i])) for i in ids[:80]])
    return cert, saved
'''
Path("/work/algebra.py").write_text(code)
exec(code)
weights = dict(np.load("/work/weights.npz"))
cert, saved = build(weights)
np.savez("/work/certificate.npz", **cert)
np.savez("/work/algebra.npz", **saved)
