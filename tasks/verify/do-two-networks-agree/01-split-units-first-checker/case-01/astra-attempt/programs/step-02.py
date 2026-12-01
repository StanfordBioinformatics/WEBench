# WHY: Construct a candidate equivalence certificate using only symbolic affine expressions
# and interval bounds over the entire box; no network is evaluated at an input.
import numpy as np
import math
from functools import reduce

W = dict(np.load("/work/weights.npz"))
D = 16 + 3*512 + 1
lo = np.zeros(D-1)
hi = np.zeros(D-1)
lo[:16] = -1
hi[:16] = 1

def bounds(e):
    c = e[..., -1]
    a = e[..., :-1]
    return (c + np.maximum(a, 0) @ lo + np.minimum(a, 0) @ hi,
            c + np.maximum(a, 0) @ hi + np.minimum(a, 0) @ lo)

def primitive(e):
    nz = e[e != 0]
    ratios = [float(v).as_integer_ratio() for v in nz]
    den = max(d for n,d in ratios)
    ints = [n*(den//d) for n,d in ratios]
    num = reduce(math.gcd, (abs(v) for v in ints))
    s = num / den
    return e / s, s

cert = {}
H = {}
history = {}
groups = {}
for N in ("A", "B"):
    for name in ("kind", "group"):
        cert[N.lower()+"_"+name] = np.zeros((3,256))
    cert[N.lower()+"_scale"] = np.ones((3,256))
    H[N] = np.zeros((16,D))
    H[N][np.arange(16), np.arange(16)] = 1

for layer in range(1,4):
    reps, lookup, members = [], {}, []
    for N in ("A", "B"):
        P = W[f"{N}_W{layer}"] @ H[N]
        P[:,-1] += W[f"{N}_b{layer}"]
        lower, upper = bounds(P)
        out = np.zeros_like(P)
        for i,e in enumerate(P):
            if upper[i] <= 0:
                kind = 0
            elif lower[i] >= 0:
                kind = 1
                out[i] = e
            else:
                kind = 2
                ref, scale = primitive(e)
                ref[ref == 0] = 0
                key = ref.tobytes()
                if key not in lookup:
                    k = len(reps)
                    lookup[key] = k
                    reps.append(ref)
                    members.append([])
                    assert k < 512
                    _, u = bounds(ref)
                    hi[16+(layer-1)*512+k] = max(0, u)
                k = lookup[key]
                members[k].append((N,i))
                cert[N.lower()+"_group"][layer-1,i] = k
                cert[N.lower()+"_scale"][layer-1,i] = scale
                out[i,16+(layer-1)*512+k] = scale
            cert[N.lower()+"_kind"][layer-1,i] = kind
        history[f"{N}_P{layer}"] = P
        history[f"{N}_L{layer}"] = lower
        history[f"{N}_U{layer}"] = upper
        H[N] = out
        counts = np.bincount(cert[N.lower()+"_kind"][layer-1].astype(int),minlength=3)
        print("layer",layer,N,"kind counts",counts,
              "scale range", cert[N.lower()+"_scale"][layer-1].min(),
              cert[N.lower()+"_scale"][layer-1].max())
    groups[f"reps{layer}"] = np.array(reps)
    history[f"members{layer}"] = np.array([str(m) for m in members])
    shared = sum(len({N for N,i in m}) == 2 for m in members)
    print("groups",len(reps),"shared across networks",shared,
          "largest primitive coefficient",np.max(np.abs(reps)) if reps else 0)

Y = {}
for N in ("A","B"):
    Y[N] = W[f"{N}_W4"] @ H[N]
    Y[N][0,-1] += W[f"{N}_b4"][0]
diff = Y["A"]-Y["B"]
print("Output expression discrepancy:",np.max(np.abs(diff)),
      "nonzero terms",np.count_nonzero(diff),
      "A coefficient max",np.max(np.abs(Y["A"])))
print("Nonzero difference terms:",[(int(i),float(diff[0,i])) for i in np.flatnonzero(diff)][:80])
np.savez("/work/candidate_cert.npz", **cert)
np.savez("/work/symbolic.npz", **history, **groups, lo=lo, hi=hi, YA=Y["A"], YB=Y["B"])
