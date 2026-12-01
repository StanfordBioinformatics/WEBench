# WHY: Construct a candidate equivalence certificate using symbolic affine substitution and box bounds only.
import numpy as np, math
from functools import reduce
from pathlib import Path

code = r'''
import numpy as np, math
from functools import reduce

W = np.load("/work/weights.npz")
D = 1 + 16 + 3*512
lo, hi = np.zeros(D), np.zeros(D)
lo[0] = hi[0] = 1
lo[1:17], hi[1:17] = -1, 1
H = {}
cert = {}
for n in ("A", "B"):
    H[n] = np.zeros((16,D))
    H[n][:,1:17] = np.eye(16)
    for name in ("kind", "group"):
        cert[f"{n.lower()}_{name}"] = np.zeros((3,256), dtype=np.float64)
    cert[f"{n.lower()}_scale"] = np.ones((3,256), dtype=np.float64)

def bounds(p):
    return (np.maximum(p,0) @ lo + np.minimum(p,0) @ hi,
            np.maximum(p,0) @ hi + np.minimum(p,0) @ lo)

def canonical(p):
    inds = np.flatnonzero(p)
    rats = [float(p[i]).as_integer_ratio() for i in inds]
    den = max(q for a,q in rats)
    nums = [a*(den//q) for a,q in rats]
    g = reduce(math.gcd, nums)
    scale = g/den
    nums = [a//g for a in nums]
    key = tuple(zip(inds.tolist(), nums))
    return key, scale, p/scale

preacts, groupexpr = {}, {}
for l in range(3):
    table, exprs, nextH = {}, [], {}
    for n in ("A","B"):
        P = W[f"{n}_W{l+1}"] @ H[n]
        P[:,0] += W[f"{n}_b{l+1}"]
        preacts[f"{n}{l+1}"] = P.copy()
        L,U = bounds(P)
        out = np.zeros((256,D))
        for i,p in enumerate(P):
            if U[i] <= 0:
                kind = 0
            elif L[i] >= 0:
                kind = 1
                out[i] = p
            else:
                kind = 2
                key,s,e = canonical(p)
                if key not in table:
                    k = len(table)
                    table[key] = k
                    exprs.append(e)
                    _,upper = bounds(e)
                    hi[17+512*l+k] = max(0,upper)
                k = table[key]
                cert[f"{n.lower()}_group"][l,i] = k
                cert[f"{n.lower()}_scale"][l,i] = s
                out[i,17+512*l+k] = s
            cert[f"{n.lower()}_kind"][l,i] = kind
        nextH[n] = out
        print("layer", l+1, n,
              "kind counts", np.bincount(cert[f"{n.lower()}_kind"][l].astype(int),minlength=3),
              "cumulative groups",len(table))
    H = nextH
    groupexpr[f"layer{l+1}"] = np.array(exprs)
    print("scale range", min(cert[f"{n.lower()}_scale"][l].min() for n in ("A","B")),
          max(cert[f"{n.lower()}_scale"][l].max() for n in ("A","B")))
Y = {}
for n in ("A","B"):
    Y[n] = (W[f"{n}_W4"] @ H[n])[0]
    Y[n][0] += W[f"{n}_b4"][0]
diff = Y["A"]-Y["B"]
print("output largest coefficient A",np.max(np.abs(Y["A"])))
print("output residual max",np.max(np.abs(diff)),"nonzero coefficients",np.count_nonzero(diff))
print("residual entries",[(int(i),float(diff[i])) for i in np.flatnonzero(diff)][:80])
np.savez("/work/candidate_cert.npz", verdict=np.ones(1), x=np.zeros(16), **cert)
np.savez("/work/symbolic.npz", lo=lo, hi=hi, YA=Y["A"], YB=Y["B"],
         **preacts, **groupexpr)
'''
Path("/work/build_certificate.py").write_text(code)
exec(compile(code, "/work/build_certificate.py", "exec"))
