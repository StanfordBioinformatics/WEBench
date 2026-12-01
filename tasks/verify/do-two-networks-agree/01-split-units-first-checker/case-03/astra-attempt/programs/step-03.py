# WHY: Construct and check shared affine-expression groups using weights and box bounds only.
import numpy as np
from pathlib import Path
script = r'''
import numpy as np
D = np.load("/work/weights.npz")
dim = 17 + 3*512
lo = np.zeros(dim); hi = np.zeros(dim)
lo[0] = hi[0] = 1
lo[1:17] = -1; hi[1:17] = 1
H = {}
for n in ("A","B"):
    H[n] = np.zeros((16,dim))
    H[n][:,1:17] = np.eye(16)
cert = {}
for n in ("A","B"):
    cert[n+"_kind"] = np.zeros((3,256))
    cert[n+"_group"] = np.zeros((3,256))
    cert[n+"_scale"] = np.ones((3,256))
pre = {}
reps = {}
bounds = {}
for l in (1,2,3):
    gs = []; lookup = {}; members = []
    newH = {}
    for n in ("A","B"):
        P = D[f"{n}_W{l}"] @ H[n]
        P[:,0] += D[f"{n}_b{l}"]
        pre[(n,l)] = P
        low = np.maximum(P,0) @ lo + np.minimum(P,0) @ hi
        high = np.maximum(P,0) @ hi + np.minimum(P,0) @ lo
        bounds[(n,l)] = (low,high)
        out = np.zeros((256,dim))
        for i,p in enumerate(P):
            if high[i] <= 0:
                kind = 0
            elif low[i] >= 0:
                kind = 1
                out[i] = p
            else:
                kind = 2
                s = np.max(np.abs(p))
                e = p/s
                e[e==0] = 0
                key = np.round(e,12).tobytes()
                k = lookup.get(key)
                if k is None:
                    k = len(gs)
                    assert k < 512
                    lookup[key] = k
                    gs.append(e.copy()); members.append([])
                    u = max(0., np.maximum(e,0) @ hi + np.minimum(e,0) @ lo)
                    hi[17+(l-1)*512+k] = u
                assert np.max(np.abs(e-gs[k])) <= 1e-9*(1+np.max(np.abs(gs[k])))
                members[k].append((n,i,s))
                cert[n+"_group"][l-1,i] = k
                cert[n+"_scale"][l-1,i] = s
                out[i,17+(l-1)*512+k] = s
            cert[n+"_kind"][l-1,i] = kind
        newH[n] = out
        print(n,l,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3).tolist(),
              "bound extremes", float(low.min()),float(high.max()))
    H = newH
    reps[l] = gs
    shared = sum(len(set(n for n,_,_ in m))==2 for m in members)
    print("layer",l,"groups",len(gs),"shared",shared,"only A/B",
          sum(all(n=="A" for n,_,_ in m) for m in members),
          sum(all(n=="B" for n,_,_ in m) for m in members))
    for k,m in enumerate(members):
        if len(set(n for n,_,_ in m))==1:
            print("unshared",l,k,m[:8])
Y = {}
for n in ("A","B"):
    Y[n] = (D[f"{n}_W4"] @ H[n])[0]
    Y[n][0] += D[f"{n}_b4"][0]
diff = Y["A"]-Y["B"]
print("output largest coefficient",np.max(np.abs(Y["A"])),
      "difference max",np.max(np.abs(diff)))
nz = np.flatnonzero(np.abs(diff)>1e-8)
print("output difference nonzero",[(int(j),float(diff[j])) for j in nz])
np.savez("/work/symbolic.npz", **{
    **{f"P_{n}_{l}":p for (n,l),p in pre.items()},
    **{f"R_{l}":np.array(r) for l,r in reps.items()},
    **{f"H_{n}":h for n,h in H.items()},
    "Y_A":Y["A"],"Y_B":Y["B"],"lo":lo,"hi":hi})
np.savez("/work/certificate.npz", **cert)
'''
Path("/work/build_certificate.py").write_text(script)
exec(compile(script, "/work/build_certificate.py", "exec"))
