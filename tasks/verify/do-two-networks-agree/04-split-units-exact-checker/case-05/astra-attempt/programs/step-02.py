# WHY: Construct and check layerwise symbolic identities and box bounds exactly,
# without evaluating any network at a specific input.
from pathlib import Path
code = r'''
import numpy as np
import math, pickle, time
from fractions import Fraction

W = dict(np.load("/work/weights.npz"))
cert = {"verdict": np.array([1.], dtype=np.float64),
        "x": np.zeros(16, dtype=np.float64)}
for n in ("a", "b"):
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

def denom_exp(a):
    return max(float(v).as_integer_ratio()[1].bit_length()-1 for v in a.flat)

def int_array(a, e):
    flat = []
    for v in a.flat:
        p, q = float(v).as_integer_ratio()
        flat.append(p * (2**e // q))
    return np.array(flat, dtype=object).reshape(a.shape)

# Constant is column 0; the next 16 columns are the input variables.
names = [("constant",)] + [("x", j) for j in range(16)]
lo = [1] + [-1]*16
hi = [1] + [1]*16
H0 = np.zeros((16,17), dtype=object)
for j in range(16):
    H0[j,j+1] = 1
H = {"A": H0.copy(), "B": H0.copy()}
hexp = 0
records = []
start = time.time()

for layer in range(1,4):
    wexp = max(denom_exp(W[f"{n}_{s}{layer}"]) for n in ("A","B") for s in ("W","b"))
    zexp = hexp + wexp
    width = len(names)
    Z = {}
    for n in ("A", "B"):
        wi = int_array(W[f"{n}_W{layer}"], wexp)
        bi = int_array(W[f"{n}_b{layer}"], wexp)
        Z[n] = wi @ H[n]
        Z[n][:,0] += bi * (2**hexp)
    newH = {n: np.zeros((256, width+512), dtype=object) for n in ("A","B")}
    groups, defs, members, bounds = {}, [], [], {}
    for n in ("A","B"):
        bnds = []
        for i in range(256):
            z = Z[n][i]
            lower = sum(int(c)*(lo[j] if c >= 0 else hi[j]) for j,c in enumerate(z))
            upper = sum(int(c)*(hi[j] if c >= 0 else lo[j]) for j,c in enumerate(z))
            bnds.append((lower, upper))
            if upper <= 0:
                kind = 0
            elif lower >= 0:
                kind = 1
                newH[n][i,:width] = z
            else:
                kind = 2
                g = math.gcd(*(int(c) for c in z))
                key = tuple(int(c)//g for c in z)
                if key not in groups:
                    k = len(groups)
                    groups[key] = k
                    defs.append(key)
                    members.append([])
                    # All bounds of canonical expressions remain integers.
                    assert upper % g == 0
                    names.append(("g",layer,k))
                    lo.append(0)
                    hi.append(max(0, upper//g))
                k = groups[key]
                members[k].append((n,i))
                exact_scale = Fraction(g,2**zexp)
                scale = float(exact_scale)
                assert Fraction(scale) == exact_scale
                assert 1e-12 <= scale <= 1e12
                cert[n.lower()+"_group"][layer-1,i] = k
                cert[n.lower()+"_scale"][layer-1,i] = scale
                newH[n][i,width+k] = g
            cert[n.lower()+"_kind"][layer-1,i] = kind
        bounds[n] = bnds
    H = {n: newH[n][:,:len(names)].copy() for n in ("A","B")}
    hexp = zexp
    records.append(dict(layer=layer, Z=Z, exp=zexp, defs=defs, members=members,
                        bounds=bounds, H=H, names=names.copy(), lo=lo.copy(), hi=hi.copy()))
    shared = sum(len(set(n for n,i in m)) == 2 for m in members)
    print("Layer",layer,"denominator exponent",zexp,"groups",len(groups),"shared",shared,
          "elapsed",round(time.time()-start,2), flush=True)
    for n in ("a","b"):
        vals, counts = np.unique(cert[n+"_kind"][layer-1], return_counts=True)
        print(n, "kind counts", dict(zip(vals.astype(int),counts)),
              "scales",cert[n+"_scale"][layer-1].min(),cert[n+"_scale"][layer-1].max(), flush=True)

wexp = max(denom_exp(W[f"{n}_{s}4"]) for n in ("A","B") for s in ("W","b"))
out_exp = hexp+wexp
Y = {}
for n in ("A","B"):
    Y[n] = (int_array(W[f"{n}_W4"],wexp) @ H[n])[0]
    Y[n][0] += int_array(W[f"{n}_b4"],wexp)[0] * 2**hexp
diff = Y["A"]-Y["B"]
nz = [(names[j], str(Fraction(int(c),2**out_exp))) for j,c in enumerate(diff) if c]
print("Output expression difference: nonzero coefficients",len(nz), flush=True)
print(nz[:50], flush=True)
np.savez("/work/proposed_certificate.npz", **cert)
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(records=records,names=names,lo=lo,hi=hi,Y=Y,out_exp=out_exp,diff=diff),f)
if not nz:
    np.savez("/work/answer.npz", **cert)
    print("Exact symbolic equivalence proved; answer.npz written.", flush=True)
else:
    print("The current certificate does not prove equivalence.", flush=True)
'''
Path("/work/symbolic.py").write_text(code)
exec(compile(code, "/work/symbolic.py", "exec"))
