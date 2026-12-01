# WHY: Build the requested certificate using exact affine algebra and box bounds, not point evaluations.
import numpy as np, math, pickle, time
from functools import reduce

w = dict(np.load("/work/weights.npz"))
start = time.time()

def denom(a):
    return max(float(v).as_integer_ratio()[1] for v in a.flat)

def integers(a, d):
    out = np.empty(a.shape, dtype=object)
    for ind in np.ndindex(a.shape):
        n, q = float(a[ind]).as_integer_ratio()
        assert d % q == 0
        out[ind] = n * (d // q)
    return out

H = {n: np.concatenate([np.zeros((16,1), dtype=object),
                        np.eye(16, dtype=object)], axis=1) for n in "AB"}
P = 1
lo = [1] + [-1]*16
hi = [1] + [1]*16
cert = {n: {k: np.full((3,256), 1.0 if k == "scale" else 0.0)
            for k in ["kind","group","scale"]} for n in "AB"}
layers = []

for l in range(1,4):
    Q = max(denom(w[f"{n}_{t}{l}"]) for n in "AB" for t in ["W","b"])
    D = P*Q
    Z = {}
    for n in "AB":
        Z[n] = integers(w[f"{n}_W{l}"], Q) @ H[n]
        Z[n][:,0] += integers(w[f"{n}_b{l}"], Q)*P
    groups, lookup, records = [], {}, {}
    for n in "AB":
        records[n] = []
        for i,row in enumerate(Z[n]):
            lb = sum(int(c)*(lo[j] if c >= 0 else hi[j]) for j,c in enumerate(row))
            ub = sum(int(c)*(hi[j] if c >= 0 else lo[j]) for j,c in enumerate(row))
            if ub <= 0:
                kind,g,snum = 0,0,0
            elif lb >= 0:
                kind,g,snum = 1,0,0
            else:
                kind = 2
                snum = reduce(math.gcd, (abs(int(v)) for v in row))
                key = tuple(int(v)//snum for v in row)
                if key not in lookup:
                    g = len(groups)
                    lookup[key] = g
                    assert ub % snum == 0
                    groups.append({"e":key, "upper":max(0,ub//snum), "first":(n,i)})
                g = lookup[key]
                s = snum/D
                assert 1e-12 <= s <= 1e12
                a,b = float(s).as_integer_ratio()
                assert a*D == snum*b
                cert[n]["scale"][l-1,i] = s
            cert[n]["kind"][l-1,i] = kind
            cert[n]["group"][l-1,i] = g
            records[n].append((kind,g,snum,lb,ub))
    olddim = len(lo)
    newdim = olddim+len(groups)
    for n in "AB":
        Hnew = np.zeros((256,newdim), dtype=object)
        for i,(kind,g,snum,lb,ub) in enumerate(records[n]):
            if kind == 1:
                Hnew[i,:olddim] = Z[n][i]
            elif kind == 2:
                Hnew[i,olddim+g] = snum
        H[n] = Hnew
    lo += [0]*len(groups)
    hi += [g["upper"] for g in groups]
    layers.append({"Z":Z, "D":D, "groups":groups, "records":records,
                   "old_dim":olddim, "H":H.copy(), "lo":lo.copy(), "hi":hi.copy()})
    P = D
    print("layer",l,"groups",len(groups),"denominator",D, "dimension",newdim)
    for n in "AB":
        print(n, "kind counts",np.bincount(cert[n]["kind"][l-1].astype(int),minlength=3),
              "scale range", (cert[n]["scale"][l-1].min(),cert[n]["scale"][l-1].max()))
    assert len(groups) <= 512

Q = max(denom(w[f"{n}_{t}4"]) for n in "AB" for t in ["W","b"])
Y = {}
for n in "AB":
    Y[n] = integers(w[f"{n}_W4"],Q) @ H[n]
    Y[n][0,0] += int(integers(w[f"{n}_b4"],Q)[0])*P
diff = Y["A"][0]-Y["B"][0]
nonzero = [(i,int(c)) for i,c in enumerate(diff) if c]
print("Output difference denominator:",P*Q)
print("Nonzero output-difference coefficients:",nonzero)
print("Elapsed seconds",time.time()-start)
with open("/work/algebra.pkl","wb") as f:
    pickle.dump({"layers":layers,"cert":cert,"Y":Y,"Yden":P*Q,"diff":diff},f)
if not nonzero:
    answer = {"verdict":np.ones(1), "x":np.zeros(16)}
    for n in "AB":
        for k in ["kind","group","scale"]:
            answer[n.lower()+"_"+k] = cert[n][k]
    np.savez("/work/answer.npz",**answer)
    print("Exact output expressions are identical; saved certificate.")
