# WHY: Build globally valid symbolic formulas using ReLU homogeneity and
# ReLU(-t)=ReLU(t)-t, plus domain-wide interval bounds. No input is evaluated.
import numpy as np, pickle
from pathlib import Path

code = r'''
import numpy as np

def simplify(W):
    n = 12
    atoms = []
    cache = {}
    nonneg = set()
    lo = [-1.0]*12
    hi = [1.0]*12
    H = np.zeros((12, 13))
    H[:, 1:] = np.eye(12)
    layers = []

    def canonical(p):
        nz = np.flatnonzero(p)
        if not len(nz):
            return 1.0, p.copy(), ()
        mag = np.max(np.abs(p))
        scale = np.ldexp(1.0, int(np.floor(np.log2(mag))))
        if p[nz[0]] < 0:
            scale = -scale
        t = p/scale
        key = tuple((int(j), float(t[j])) for j in np.flatnonzero(t))
        return scale, t, key

    def bounds(p):
        v = p[1:]
        l = p[0] + np.maximum(v,0) @ np.array(lo[:len(v)]) + np.minimum(v,0) @ np.array(hi[:len(v)])
        u = p[0] + np.maximum(v,0) @ np.array(hi[:len(v)]) + np.minimum(v,0) @ np.array(lo[:len(v)])
        return l, u

    for k in range(1,7):
        P = W[f"W{k}"] @ H
        P[:,0] += W[f"b{k}"]
        outputs = []
        before = len(atoms)
        stable = 0
        for p0 in P:
            p = np.pad(p0, (0, 1+len(lo)-len(p0)))
            l,u = bounds(p)
            scale,t,key = canonical(p)
            # Remember signed, normalised forms already known nonnegative.
            signedkey = (int(np.sign(scale)), key)
            if l >= 0 or signedkey in nonneg:
                q = p.copy()
                stable += 1
            elif u <= 0 or (-int(np.sign(scale)), key) in nonneg:
                q = np.zeros_like(p)
                stable += 1
            else:
                if key not in cache:
                    j = len(lo)
                    cache[key] = j
                    tl,tu = bounds(t)
                    atoms.append(dict(index=j, layer=k, unit=len(outputs), form=t.copy(),
                                      lower=max(0.,tl), upper=max(0.,tu)))
                    lo.append(max(0.,tl))
                    hi.append(max(0.,tu))
                    p = np.pad(p,(0,1))
                    t = np.pad(t,(0,1))
                j = cache[key]
                q = np.zeros(1+len(lo))
                q[1+j] = abs(scale)
                if scale < 0:
                    q[:len(t)] -= abs(scale)*t
            s,tt,kk = canonical(q)
            if kk:
                nonneg.add((int(np.sign(s)),kk))
            outputs.append(q)
        H = np.array([np.pad(q,(0,1+len(lo)-len(q))) for q in outputs])
        layers.append(H.copy())
        print("layer", k, "new atoms", len(atoms)-before, "total atoms", len(atoms),
              "stable/known nonnegative", stable, "coefficient max", np.max(np.abs(H)))
    out = (W["W7"] @ H)[0]
    out[0] += W["b7"][0]
    return dict(atoms=atoms, layers=layers, output=out, lo=np.array(lo), hi=np.array(hi))

def describe(p):
    parts=[]
    if p[0]: parts.append(str(p[0]))
    for j in np.flatnonzero(p[1:]):
        name = f"x{j}" if j<12 else f"r{j-12}"
        parts.append(f"{p[j+1]:g}*{name}")
    return " + ".join(parts) or "0"
'''
Path('/work/symbolic.py').write_text(code)
exec(code)
model=simplify(W)
with open('/work/symbolic.pkl','wb') as f: pickle.dump(model,f)
print("\nSYMBOLIC OUTPUT:", describe(model['output']))
for a in model['atoms']:
    print(f"r{a['index']-12} (layer {a['layer']}, unit {a['unit']}): relu({describe(a['form'])})")
