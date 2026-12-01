# WHY: Construct an algebraic certificate using affine expressions and whole-box interval bounds only.
from pathlib import Path
code = r'''
import math
import numpy as np
from functools import reduce

D = np.load("/work/weights_copy.npz")
NV = 16 + 3*512
DIM = NV + 1

def canonical(p):
    nz = p[p != 0]
    ratios = [float(v).as_integer_ratio() for v in nz]
    den = max(d for n,d in ratios)
    nums = [n*(den//d) for n,d in ratios]
    g = reduce(math.gcd, nums)
    maxint = max(abs(n//g) for n in nums)
    power = maxint.bit_length()-1
    s = math.ldexp(g/den, power)
    e = p/s
    e[e == 0] = 0.0
    return s,e

def bounds(p,u):
    lo = p[-1] - np.abs(p[:16]).sum()
    hi = p[-1] + np.abs(p[:16]).sum()
    lo += np.minimum(p[16:NV],0) @ u[16:NV]
    hi += np.maximum(p[16:NV],0) @ u[16:NV]
    return float(lo),float(hi)

def analyze(verbose=True):
    u = np.zeros(NV)
    u[:16] = 1
    cert = {}
    H = {}
    saved = {}
    for N in "AB":
        cert[N+"_kind"] = np.zeros((3,256))
        cert[N+"_group"] = np.zeros((3,256))
        cert[N+"_scale"] = np.ones((3,256))
        H[N] = np.zeros((16,DIM))
        H[N][:,:16] = np.eye(16)
    for l in range(1,4):
        groups = []
        lookup = {}
        usages = []
        for N in "AB":
            P = D[f"{N}_W{l}"] @ H[N]
            P[:,-1] += D[f"{N}_b{l}"]
            Q = np.zeros((256,DIM))
            bs = np.empty((256,2))
            for i,p in enumerate(P):
                lo,hi = bounds(p,u)
                bs[i] = [lo,hi]
                if hi <= 0:
                    kind = 0
                elif lo >= 0:
                    kind = 1
                    Q[i] = p
                else:
                    kind = 2
                    s,e = canonical(p)
                    key = e.tobytes()
                    k = lookup.get(key)
                    if k is None:
                        # Allow for harmless rounding, but do not merge genuinely distinct expressions.
                        for j,ej in enumerate(groups):
                            if np.max(np.abs(e-ej)) <= 1e-12:
                                k = j
                                break
                    if k is None:
                        k = len(groups)
                        groups.append(e)
                        usages.append([])
                        lookup[key] = k
                        u[16+(l-1)*512+k] = max(0,bounds(e,u)[1])
                    usages[k].append((N,i,s))
                    cert[N+"_group"][l-1,i] = k
                    cert[N+"_scale"][l-1,i] = s
                    Q[i,16+(l-1)*512+k] = s
                cert[N+"_kind"][l-1,i] = kind
            saved[f"{N}_P{l}"] = P
            saved[f"{N}_H{l}"] = Q
            saved[f"{N}_bounds{l}"] = bs
            H[N] = Q
            if verbose:
                print("layer",l,N,"kinds",
                      np.bincount(cert[N+"_kind"][l-1].astype(int),minlength=3),
                      "scales",cert[N+"_scale"][l-1].min(),cert[N+"_scale"][l-1].max())
        saved[f"groups{l}"] = np.array(groups)
        if verbose:
            shared = sum(len(set(a[0] for a in use)) == 2 for use in usages)
            print("groups",len(groups),"shared",shared,
                  "unshared",[(j,use) for j,use in enumerate(usages)
                              if len(set(a[0] for a in use)) != 2][:30])
    Y = {}
    for N in "AB":
        Y[N] = (D[f"{N}_W4"] @ H[N]).ravel()
        Y[N][-1] += D[f"{N}_b4"][0]
        saved[N+"_Y"] = Y[N]
    delta = Y["A"]-Y["B"]
    saved["delta"] = delta
    saved["upper"] = u
    if verbose:
        inds = np.flatnonzero(delta)
        print("output residual max:",np.max(np.abs(delta)),
              "tolerance:",1e-9*(1+np.max(np.abs(Y["A"]))))
        print("nonzero output residuals:",[(int(i),float(delta[i])) for i in inds][:100])
    np.savez("/work/algebra.npz",**saved)
    out = dict(verdict=np.array([1.0]),x=np.zeros(16))
    for N in "AB":
        for what in ("kind","group","scale"):
            out[N.lower()+"_"+what] = cert[N+"_"+what]
    np.savez("/work/answer.npz",**out)
    return cert,saved

if __name__ == "__main__":
    analyze()
'''
Path("/work/analyze.py").write_text(code)
exec(compile(code, "/work/analyze.py", "exec"))
