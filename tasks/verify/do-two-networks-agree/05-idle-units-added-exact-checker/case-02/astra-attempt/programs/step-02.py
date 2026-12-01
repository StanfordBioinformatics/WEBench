# WHY: Construct a certificate using exact affine algebra and box bounds, without network evaluation.
import numpy as np, math, pickle, time
from fractions import Fraction
from functools import reduce

W = dict(np.load("/work/weights_copy.npz"))
cert = {}
for n in ("a", "b"):
    cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
    cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)

# Columns are constant, input variables, then shared ReLU group variables.
H0 = np.zeros((16,17), dtype=object)
for i in range(16):
    H0[i,i+1] = 1
H = {"A":H0.copy(), "B":H0.copy()}
q = 0
low = [1] + [-1]*16
high = [1] + [1]*16
history = []
t0 = time.time()

def precision(arrays):
    return max(float(v).as_integer_ratio()[1].bit_length()-1
               for a in arrays for v in np.asarray(a).ravel())
def to_int(a, p):
    out = np.empty(a.shape, dtype=object)
    for idx in np.ndindex(a.shape):
        num, den = float(a[idx]).as_integer_ratio()
        out[idx] = num * ((1<<p)//den)
    return out

for layer in range(1,4):
    p = precision([W[f"{n}_{t}{layer}"] for n in ("A","B") for t in ("W","b")])
    d = p+q
    zs = {}
    for n in ("A","B"):
        zs[n] = to_int(W[f"{n}_W{layer}"],p) @ H[n]
        zs[n][:,0] += to_int(W[f"{n}_b{layer}"],p)*(1<<q)
    groups = {}
    defs, uppers = [], []
    records = {"A":[], "B":[]}
    bounds = {}
    for n in ("A","B"):
        bounds[n] = []
        for i,z in enumerate(zs[n]):
            lo = sum(c*(low[j] if c >= 0 else high[j]) for j,c in enumerate(z))
            hi = sum(c*(high[j] if c >= 0 else low[j]) for j,c in enumerate(z))
            bounds[n].append((lo,hi))
            if hi <= 0:
                kind, group, gcdval = 0, 0, 0
            elif lo >= 0:
                kind, group, gcdval = 1, 0, 0
            else:
                kind = 2
                gcdval = reduce(math.gcd, (abs(int(c)) for c in z), 0)
                key = tuple(int(c)//gcdval for c in z)
                if key not in groups:
                    groups[key] = len(defs)
                    defs.append(key)
                    assert hi % gcdval == 0
                    uppers.append(max(0,hi//gcdval))
                group = groups[key]
                scaleq = Fraction(gcdval,1<<d)
                scale = float(scaleq)
                assert Fraction.from_float(scale) == scaleq
                assert 1e-12 <= scale <= 1e12
                cert[n.lower()+"_scale"][layer-1,i] = scale
            cert[n.lower()+"_kind"][layer-1,i] = kind
            cert[n.lower()+"_group"][layer-1,i] = group
            records[n].append((kind,group,gcdval))
    assert len(defs) <= 512
    olddim = len(low)
    newH = {}
    for n in ("A","B"):
        newH[n] = np.zeros((256,olddim+len(defs)),dtype=object)
        for i,(kind,group,gcdval) in enumerate(records[n]):
            if kind == 1:
                newH[n][i,:olddim] = zs[n][i]
            elif kind == 2:
                newH[n][i,olddim+group] = gcdval
    history.append(dict(layer=layer, q=d, zs=zs, records=records,
                        definitions=defs, uppers=uppers, bounds=bounds,
                        olddim=olddim, low=low.copy(), high=high.copy()))
    low += [0]*len(defs)
    high += uppers
    H,q = newH,d
    print("layer",layer,"denominator power",q,"shared groups",len(defs),
          "kinds", {n:np.bincount(cert[n.lower()+"_kind"][layer-1].astype(int),minlength=3).tolist()
                    for n in ("A","B")}, "elapsed",round(time.time()-t0,2))

p = precision([W[f"{n}_{t}4"] for n in ("A","B") for t in ("W","b")])
outputs = {}
for n in ("A","B"):
    outputs[n] = (to_int(W[f"{n}_W4"],p) @ H[n])[0]
    outputs[n][0] += int(to_int(W[f"{n}_b4"],p)[0])*(1<<q)
diff = outputs["A"]-outputs["B"]
nz = [(j,str(Fraction(int(c),1<<(p+q)))) for j,c in enumerate(diff) if c]
print("Exact output expression difference:", nz[:40], "nonzero coefficient count",len(nz))
print("Total algebra time",time.time()-t0)
with open("/work/algebra.pkl","wb") as f:
    pickle.dump(dict(history=history,H=H,q=q,low=low,high=high,
                     outputs=outputs,output_q=p+q,diff=diff),f)
np.savez("/work/certificate_candidate.npz", **cert)
if not nz:
    np.savez("/work/answer.npz",verdict=np.array([1.0]),x=np.zeros(16),**cert)
    print("Wrote equality certificate to /work/answer.npz")
else:
    print("Certificate does not yet establish equality.")
