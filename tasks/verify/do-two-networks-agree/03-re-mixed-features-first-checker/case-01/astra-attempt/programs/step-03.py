# WHY: Construct the specified symbolic certificate using weights and box bounds only.
import numpy as np
from math import gcd
from functools import reduce
from pathlib import Path

script = r'''
import numpy as np
from math import gcd
from functools import reduce

D = 17 + 3*512
lo = np.zeros(D); hi = np.zeros(D)
lo[0] = hi[0] = 1
lo[1:17] = -1; hi[1:17] = 1
H = {}
for n in ("A", "B"):
    H[n] = np.zeros((16,D))
    H[n][:,1:17] = np.eye(16)
cert = {}
diagnostic = {}
for n in ("A", "B"):
    cert[n+"_kind"] = np.zeros((3,256))
    cert[n+"_group"] = np.zeros((3,256))
    cert[n+"_scale"] = np.ones((3,256))

def bounds(E):
    return (np.maximum(E,0) @ lo + np.minimum(E,0) @ hi,
            np.maximum(E,0) @ hi + np.minimum(E,0) @ lo)

def primitive(row):
    ids = np.flatnonzero(row)
    ratios = [float(row[j]).as_integer_ratio() for j in ids]
    den = max(d for a,d in ratios)
    ints = [a*(den//d) for a,d in ratios]
    common = reduce(gcd, (abs(a) for a in ints))
    scale = common/den
    key = tuple((int(j), a//common) for j,a in zip(ids,ints))
    return key, scale

for l in range(3):
    groups = {}
    reps = []
    members = []
    for n in ("A", "B"):
        E = W[f"{n}_W{l+1}"] @ H[n]
        E[:,0] += W[f"{n}_b{l+1}"]
        lb, ub = bounds(E)
        Hnew = np.zeros((256,D))
        for i in range(256):
            if ub[i] <= 0:
                kind = 0
            elif lb[i] >= 0:
                kind = 1
                Hnew[i] = E[i]
            else:
                kind = 2
                key, scale = primitive(E[i])
                if key not in groups:
                    k = len(groups)
                    groups[key] = k
                    rep = E[i]/scale
                    reps.append(rep)
                    members.append([])
                    hi[17 + l*512+k] = max(0, bounds(rep)[1])
                k = groups[key]
                members[k].append((n,i))
                cert[n+"_group"][l,i] = k
                cert[n+"_scale"][l,i] = scale
                Hnew[i,17+l*512+k] = scale
            cert[n+"_kind"][l,i] = kind
        H[n] = Hnew
        diagnostic[f"{n}_E{l+1}"] = E
        diagnostic[f"{n}_lb{l+1}"] = lb
        diagnostic[f"{n}_ub{l+1}"] = ub
        diagnostic[f"{n}_H{l+1}"] = Hnew
        print("Layer",l+1,n,"kinds",np.bincount(cert[n+"_kind"][l].astype(int),minlength=3))
    diagnostic[f"reps{l+1}"] = np.asarray(reps)
    shared = sum(len({n for n,i in m}) == 2 for m in members)
    print("Groups",len(groups),"shared by A/B",shared,
          "A-only",sum(all(n=="A" for n,i in m) for m in members),
          "B-only",sum(all(n=="B" for n,i in m) for m in members))
    print("Scales",min(cert[n+"_scale"][l].min() for n in ("A","B")),
          max(cert[n+"_scale"][l].max() for n in ("A","B")))
for n in ("A","B"):
    Y = W[n+"_W4"] @ H[n]
    Y[0,0] += W[n+"_b4"][0]
    diagnostic[n+"_Y"] = Y[0]
delta = diagnostic["A_Y"]-diagnostic["B_Y"]
print("Output coefficient max difference",np.max(np.abs(delta)),
      "nonzero entries",np.count_nonzero(delta),
      "A max coefficient",np.max(np.abs(diagnostic["A_Y"])))
print("Difference entries",[(int(i),float(delta[i])) for i in np.flatnonzero(delta)][:100])
diagnostic["lo"] = lo
diagnostic["hi"] = hi
np.savez("/work/symbolic.npz",**diagnostic)
np.savez("/work/certificate.npz",**cert)
'''
Path("/work/build_certificate.py").write_text(script)
exec(compile(script, "/work/build_certificate.py", "exec"))
