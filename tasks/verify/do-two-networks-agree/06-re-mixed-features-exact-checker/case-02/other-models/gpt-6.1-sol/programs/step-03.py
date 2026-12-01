# WHY: Build the proposed equivalence certificate using exact symbolic affine algebra
# and interval bounds over the entire box, without evaluating a network at any point.
import numpy as np, os, textwrap
np.savez("/work/weights.npz", **W)
code = r'''
import numpy as np, math, pickle, time
from functools import reduce

def integerize(a):
    a = np.asarray(a)
    ratios = [float(v).as_integer_ratio() for v in a.flat]
    d = max(q for p,q in ratios)
    ints = np.array([p*(d//q) for p,q in ratios], dtype=object).reshape(a.shape)
    return ints, d

def affine_layer(weight, bias, H, dh):
    wi, dw = integerize(weight)
    bi, db = integerize(bias)
    d = max(dw*dh, db)
    Z = (wi @ H)*(d//(dw*dh))
    Z[:,-1] += bi*(d//db)
    return Z, d

def bound(row, upper):
    lo = hi = int(row[-1])
    for j in range(16):
        v = int(row[j])
        lo -= abs(v)
        hi += abs(v)
    for j in range(16,len(row)-1):
        v = int(row[j])*upper[j-16]
        if v >= 0: hi += v
        else: lo += v
    return lo, hi

def build(W, path="/work/state.pkl"):
    t = time.time()
    kinds = {n:np.zeros((3,256)) for n in "AB"}
    groups = {n:np.zeros((3,256)) for n in "AB"}
    scales = {n:np.ones((3,256)) for n in "AB"}
    H = {}
    for n in "AB":
        H[n] = np.zeros((16,17), dtype=object)
        for i in range(16): H[n][i,i] = 1
    dh = 1
    upper = []
    layers = []
    for l in range(1,4):
        Z = {}; ds = {}
        for n in "AB":
            Z[n], ds[n] = affine_layer(W[n+f"_W{l}"], W[n+f"_b{l}"], H[n], dh)
        d = max(ds.values())
        for n in "AB": Z[n] *= d//ds[n]
        table = {}
        definitions = []
        us = []
        gc = {}
        bounds = {}
        for n in "AB":
            gc[n] = []
            bounds[n] = []
            for i, row in enumerate(Z[n]):
                low, high = bound(row, upper)
                bounds[n].append((low,high))
                if high <= 0:
                    kind, group, g = 0, 0, 0
                elif low >= 0:
                    kind, group, g = 1, 0, 0
                else:
                    kind = 2
                    g = reduce(math.gcd, (abs(int(v)) for v in row), 0)
                    key = tuple(int(v)//g for v in row)
                    if key not in table:
                        table[key] = len(definitions)
                        definitions.append(key)
                        us.append(max(0, bound(key, upper)[1]))
                    group = table[key]
                    scale = g/d
                    assert 1e-12 <= scale <= 1e12
                    assert float(scale).as_integer_ratio()[0]*d == g*float(scale).as_integer_ratio()[1]
                    scales[n][l-1,i] = scale
                kinds[n][l-1,i] = kind
                groups[n][l-1,i] = group
                gc[n].append(g)
        print("Layer", l, "denominator", d, "groups",len(definitions), "seconds",round(time.time()-t,2))
        for n in "AB":
            print(n, "kind counts", np.bincount(kinds[n][l-1].astype(int),minlength=3).tolist(),
                  "unique kind-2 groups",len(set(groups[n][l-1,kinds[n][l-1]==2])))
        ga = set(groups['A'][l-1,kinds['A'][l-1]==2])
        gb = set(groups['B'][l-1,kinds['B'][l-1]==2])
        print("shared, A-only, B-only:",len(ga&gb),len(ga-gb),len(gb-ga))
        nold = H["A"].shape[1]-1
        H = {}
        for n in "AB":
            H[n] = np.zeros((256, nold+len(definitions)+1),dtype=object)
            for i in range(256):
                k = int(kinds[n][l-1,i])
                if k==1:
                    H[n][i,:nold] = Z[n][i,:-1]
                    H[n][i,-1] = Z[n][i,-1]
                elif k==2:
                    H[n][i,nold+int(groups[n][l-1,i])] = gc[n][i]
        layers.append(dict(Z=Z, d=d, definitions=definitions, us=us, bounds=bounds,
                           nold=nold, H=H))
        upper += us
        dh=d
    outs={}
    ods={}
    for n in "AB":
        outs[n],ods[n] = affine_layer(W[n+"_W4"],W[n+"_b4"],H[n],dh)
    od=max(ods.values())
    delta=outs["A"]*(od//ods["A"])-outs["B"]*(od//ods["B"])
    nz = [(j,int(v)) for j,v in enumerate(delta[0]) if v]
    print("Output symbolic difference denominator:",od)
    print("Nonzero output coefficients:",nz)
    state = dict(kinds=kinds,groups=groups,scales=scales,layers=layers,
                 upper=upper,outs=outs,ods=ods,delta=delta,od=od)
    with open(path,"wb") as f: pickle.dump(state,f)
    print("Total elapsed seconds:",round(time.time()-t,2))
    return state

if __name__=="__main__":
    W = dict(np.load("/work/weights.npz"))
    build(W)
'''
open("/work/certify.py","w").write(code)
exec(compile(code, "/work/certify.py", "exec"), {"__name__":"__main__"})
