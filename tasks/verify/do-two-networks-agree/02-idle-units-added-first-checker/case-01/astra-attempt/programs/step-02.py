# WHY: Construct the requested certificate using affine-expression algebra and interval bounds only.
import numpy as np
from pathlib import Path
np.savez("/work/weights.npz", **W)
code = r'''
import numpy as np

def build(W, verbose=True):
    D = 16 + 3*512 + 1
    low = np.zeros(D-1)
    high = np.zeros(D-1)
    low[:16] = -1
    high[:16] = 1
    H0 = np.zeros((16,D))
    H0[np.arange(16), np.arange(16)] = 1
    H = {"A": H0.copy(), "B": H0.copy()}
    ans = {"verdict": np.ones(1), "x": np.zeros(16)}
    for n in "ab":
        ans[n+"_kind"] = np.zeros((3,256))
        ans[n+"_group"] = np.zeros((3,256))
        ans[n+"_scale"] = np.ones((3,256))
    records = []
    for l in range(1,4):
        refs = []
        keys = {}
        pre = {}
        outs = {}
        group_members = []
        for N in "AB":
            E = W[f"{N}_W{l}"] @ H[N]
            E[:,-1] += W[f"{N}_b{l}"]
            pre[N] = E
            lo = E[:,-1] + np.maximum(E[:,:-1],0) @ low + np.minimum(E[:,:-1],0) @ high
            hi = E[:,-1] + np.maximum(E[:,:-1],0) @ high + np.minimum(E[:,:-1],0) @ low
            O = np.zeros_like(E)
            for i, e in enumerate(E):
                n = N.lower()
                if hi[i] <= 0:
                    kind = 0
                elif lo[i] >= 0:
                    kind = 1
                    O[i] = e
                else:
                    kind = 2
                    mag = np.max(np.abs(e))
                    # Canonical key identifies positive proportionality.
                    key = (e/mag).tobytes()
                    k = keys.get(key, None)
                    if k is None:
                        # Fall back to algebraic coefficient comparison in case of rounding.
                        for j, r in enumerate(refs):
                            pivot = np.argmax(np.abs(r))
                            s = e[pivot]/r[pivot]
                            if s > 0 and np.max(np.abs(e/s-r)) <= 1e-12*(1+np.max(np.abs(r))):
                                k = j
                                break
                    if k is None:
                        k = len(refs)
                        s = float(2.0**np.floor(np.log2(mag)))
                        r = e/s
                        refs.append(r)
                        group_members.append([])
                        ub = r[-1] + np.maximum(r[:-1],0) @ high + np.minimum(r[:-1],0) @ low
                        high[16+(l-1)*512+k] = max(0,ub)
                    else:
                        r = refs[k]
                        pivot = np.argmax(np.abs(r))
                        s = e[pivot]/r[pivot]
                    keys[key] = k
                    assert 0 <= k < 512 and 1e-12 <= s <= 1e12
                    ans[n+"_group"][l-1,i] = k
                    ans[n+"_scale"][l-1,i] = s
                    O[i,16+(l-1)*512+k] = s
                    group_members[k].append((N,i))
                ans[n+"_kind"][l-1,i] = kind
            outs[N] = O
            if verbose:
                print("layer",l,N,"kinds",np.bincount(ans[N.lower()+"_kind"][l-1].astype(int),minlength=3),
                      "lo range", (lo.min(),lo.max()),"hi range",(hi.min(),hi.max()))
        H = outs
        if verbose:
            shared = sum(len(set(n for n,i in m))==2 for m in group_members)
            print("groups",len(refs),"shared",shared,
                  "A only",sum(all(n=="A" for n,i in m) for m in group_members),
                  "B only",sum(all(n=="B" for n,i in m) for m in group_members))
        records.append((pre,outs,refs,group_members))
    Y = {}
    for N in "AB":
        Y[N] = (W[f"{N}_W4"] @ H[N])[0]
        Y[N][-1] += W[f"{N}_b4"][0]
    diff = Y["A"]-Y["B"]
    if verbose:
        print("output coefficient residual max",np.max(np.abs(diff)),
              "tolerance",1e-9*(1+np.max(np.abs(Y["A"]))))
        ix = np.flatnonzero(diff)
        print("nonzero residual entries",[(int(i),float(diff[i])) for i in ix])
    return ans, records, Y, (low,high)

if __name__ == "__main__":
    import pickle
    W = dict(np.load("/work/weights.npz"))
    ans, records, Y, bounds = build(W)
    np.savez("/work/certificate_attempt.npz",**ans)
    with open("/work/symbolic.pkl","wb") as f:
        pickle.dump((records,Y,bounds),f)
'''
Path("/work/build_cert.py").write_text(code)
exec(compile(code, "/work/build_cert.py", "exec"))
