# WHY: Construct a certificate using affine-expression substitution and interval
# bounds over the entire box; no network is evaluated at a specific input.
import numpy as np
import math
from pathlib import Path

code = r'''
import numpy as np
import math

def canonical(e):
    nz = np.flatnonzero(e)
    if not len(nz):
        return e.copy(), 1.0
    ratios = [float(e[j]).as_integer_ratio() for j in nz]
    den = max(d for n, d in ratios)
    ints = [n * (den // d) for n, d in ratios]
    gcd = math.gcd(*ints)
    pm = max(abs(n // gcd) for n in ints)
    shift = (pm - 1).bit_length()
    scale = (gcd / den) * (2.0 ** shift)
    norm = e / scale
    return norm, scale

def build(W):
    dim = 16 + 3*512 + 1
    ups = np.zeros(dim-1)
    ups[:16] = 1.
    kinds = {n: np.zeros((3,256)) for n in "AB"}
    groups = {n: np.zeros((3,256)) for n in "AB"}
    scales = {n: np.ones((3,256)) for n in "AB"}
    H = {}
    inputs = np.zeros((16,dim))
    inputs[:16,:16] = np.eye(16)
    H["A"] = inputs.copy()
    H["B"] = inputs.copy()
    pre_all, out_all, reps_all, bounds_all = [], [], [], []
    for layer in range(1,4):
        lookup, reps = {}, []
        newH, allpre, bs = {}, {}, {}
        for n in "AB":
            P = W[f"{n}_W{layer}"] @ H[n]
            P[:,-1] += W[f"{n}_b{layer}"]
            lower = P[:,-1] - np.abs(P[:,:16]).sum(axis=1) + np.minimum(P[:,16:-1],0) @ ups[16:]
            upper = P[:,-1] + np.abs(P[:,:16]).sum(axis=1) + np.maximum(P[:,16:-1],0) @ ups[16:]
            O = np.zeros_like(P)
            for i, e in enumerate(P):
                if upper[i] <= 0:
                    kinds[n][layer-1,i] = 0
                elif lower[i] >= 0:
                    kinds[n][layer-1,i] = 1
                    O[i] = e
                else:
                    norm, scale = canonical(e)
                    nz = np.flatnonzero(norm)
                    key = tuple(zip(nz.tolist(), norm[nz].tolist()))
                    if key not in lookup:
                        k = len(reps)
                        if k >= 512:
                            raise RuntimeError("Too many groups")
                        lookup[key] = k
                        reps.append(norm.copy())
                        u = norm[-1] + np.abs(norm[:16]).sum() + np.maximum(norm[16:-1],0) @ ups[16:]
                        ups[16 + 512*(layer-1) + k] = max(0.,u)
                    k = lookup[key]
                    kinds[n][layer-1,i] = 2
                    groups[n][layer-1,i] = k
                    scales[n][layer-1,i] = scale
                    O[i,16+512*(layer-1)+k] = scale
            newH[n], allpre[n], bs[n] = O, P, np.stack([lower,upper])
        H = newH
        pre_all.append(allpre)
        out_all.append(newH)
        reps_all.append(np.array(reps))
        bounds_all.append(bs)
        print("layer",layer,"groups",len(reps))
        for n in "AB":
            print(n, "kinds",np.bincount(kinds[n][layer-1].astype(int),minlength=3),
                  "scales",scales[n][layer-1].min(),scales[n][layer-1].max())
        ga = set(groups["A"][layer-1][kinds["A"][layer-1]==2].astype(int))
        gb = set(groups["B"][layer-1][kinds["B"][layer-1]==2].astype(int))
        print("shared",len(ga & gb),"A-only",sorted(ga-gb),"B-only",sorted(gb-ga))
    ys = {}
    for n in "AB":
        ys[n] = (W[f"{n}_W4"] @ H[n])[0]
        ys[n][-1] += W[f"{n}_b4"][0]
    diff = ys["A"]-ys["B"]
    tol = 1e-9*(1+np.abs(ys["A"]).max())
    print("output expression max difference",np.abs(diff).max(),"tolerance",tol,
          "nonzero differences",np.count_nonzero(diff))
    print("difference terms",[(int(j),float(diff[j])) for j in np.flatnonzero(diff)])
    cert = dict(verdict=np.array([float(np.abs(diff).max()<=tol)]),x=np.zeros(16))
    for n in "AB":
        cert[n.lower()+"_kind"] = kinds[n]
        cert[n.lower()+"_group"] = groups[n]
        cert[n.lower()+"_scale"] = scales[n]
    return cert, dict(pre=pre_all,out=out_all,reps=reps_all,bounds=bounds_all,
                      upper=ups,ys=ys)
'''
Path("/work/certificate_builder.py").write_text(code)
exec(code)
with np.load("/work/weights_copy.npz") as z:
    Wd = dict(z)
cert, details = build(Wd)
np.savez("/work/certificate_candidate.npz", **cert)
import pickle
with open("/work/algebra_details.pkl","wb") as f:
    pickle.dump(details,f)
