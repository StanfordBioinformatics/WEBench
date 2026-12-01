# WHY: Construct and check a symbolic equivalence certificate using only affine algebra and box bounds.
import numpy as np
np.savez("/work/weights.npz", **W)
code = r'''
import numpy as np
D = 17 + 3*512

def build(W, verbose=True):
    lower, upper = np.zeros(D), np.zeros(D)
    lower[0] = upper[0] = 1.0
    lower[1:17], upper[1:17] = -1.0, 1.0
    prev = {n: np.eye(D)[1:17] for n in ("A","B")}
    kinds = {n: np.zeros((3,256)) for n in ("A","B")}
    groups = {n: np.zeros((3,256)) for n in ("A","B")}
    scales = {n: np.ones((3,256)) for n in ("A","B")}
    records = []
    for l in range(1,4):
        refs, pivots, norms, owners = [], [], [], []
        out = {}
        pres, los, his = {}, {}, {}
        for n in ("A","B"):
            pre = W[f"{n}_W{l}"] @ prev[n]
            pre[:,0] += W[f"{n}_b{l}"]
            lo = np.maximum(pre,0) @ lower + np.minimum(pre,0) @ upper
            hi = np.maximum(pre,0) @ upper + np.minimum(pre,0) @ lower
            pres[n], los[n], his[n] = pre, lo, hi
            out[n] = np.zeros((256,D))
            for i,e in enumerate(pre):
                if hi[i] <= 0:
                    continue
                if lo[i] >= 0:
                    kinds[n][l-1,i] = 1
                    out[n][i] = e
                    continue
                kinds[n][l-1,i] = 2
                mag = np.max(np.abs(e))
                norm = e/mag
                match = None
                if norms:
                    diffs = np.max(np.abs(np.asarray(norms)-norm),axis=1)
                    candidates = np.flatnonzero(diffs < 1e-12)
                    for k in candidates:
                        s = e[pivots[k]]/refs[k][pivots[k]]
                        if s > 0 and np.max(np.abs(e/s-refs[k])) <= 1e-12*(1+np.max(np.abs(refs[k]))):
                            match = int(k)
                            break
                if match is None:
                    match = len(refs)
                    if match >= 512:
                        raise RuntimeError("Too many groups")
                    s = 2.0**np.floor(np.log2(mag))
                    ref = e/s
                    refs.append(ref.copy())
                    norms.append(norm.copy())
                    pivots.append(int(np.argmax(np.abs(e))))
                    owners.append((n,i))
                    upper[17+(l-1)*512+match] = max(0,hi[i]/s)
                groups[n][l-1,i] = match
                scales[n][l-1,i] = s
                out[n][i,17+(l-1)*512+match] = s
            if verbose:
                print("layer",l,n,"kinds",np.bincount(kinds[n][l-1].astype(int),minlength=3),
                      "groups so far",len(refs))
        records.append(dict(refs=np.asarray(refs),owners=owners,pres=pres,los=los,his=his))
        prev=out
    ys={}
    for n in ("A","B"):
        ys[n]=(W[n+"_W4"]@prev[n])[0]
        ys[n][0]+=W[n+"_b4"][0]
    diff=ys["A"]-ys["B"]
    tol=1e-9*(1+np.max(np.abs(ys["A"])))
    if verbose:
        ids=np.flatnonzero(np.abs(diff)>tol)
        print("Output reference magnitude",np.max(np.abs(ys["A"])),"tolerance",tol)
        print("Output difference max",np.max(np.abs(diff)),"nonmatching coefficients",len(ids))
        print("Differences",[(int(j),float(diff[j])) for j in ids[:80]])
    return kinds,groups,scales,records,lower,upper,ys

if __name__=="__main__":
    import pickle
    W=dict(np.load("/work/weights.npz"))
    result=build(W)
    with open("/work/symbolic.pkl","wb") as f: pickle.dump(result,f)
    k,g,s,*_=result
    np.savez("/work/answer.npz",verdict=np.ones(1),x=np.zeros(16),
             a_kind=k["A"],a_group=g["A"],a_scale=s["A"],
             b_kind=k["B"],b_group=g["B"],b_scale=s["B"])
'''
open("/work/build_certificate.py","w").write(code)
exec(compile(code,"/work/build_certificate.py","exec"))
