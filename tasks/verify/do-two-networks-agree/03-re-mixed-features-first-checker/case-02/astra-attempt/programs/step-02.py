# WHY: Construct the specified algebraic equivalence certificate using only weights and interval bounds on the full box.
import numpy as np
from pathlib import Path
W = np.load("/work/weights_copy.npz")
d = 16 + 3*512 + 1
lo = np.zeros(d); hi = np.zeros(d)
lo[:16] = -1; hi[:16] = 1
lo[-1] = hi[-1] = 1
rep = {}
for n in "AB":
    rep[n] = np.zeros((16, d))
    rep[n][:, :16] = np.eye(16)
cert = {}
for n in "AB":
    cert[n+"_kind"] = np.zeros((3,256))
    cert[n+"_group"] = np.zeros((3,256))
    cert[n+"_scale"] = np.ones((3,256))
expressions = {}
group_refs = []
for l in range(1,4):
    refs = []
    members = []
    nextrep = {}
    for n in "AB":
        E = W[f"{n}_W{l}"] @ rep[n]
        E[:,-1] += W[f"{n}_b{l}"]
        expressions[f"{n}_E{l}"] = E
        lower = np.maximum(E,0) @ lo + np.minimum(E,0) @ hi
        upper = np.maximum(E,0) @ hi + np.minimum(E,0) @ lo
        R = np.zeros_like(E)
        for i,e in enumerate(E):
            if upper[i] <= 0:
                kind = 0
            elif lower[i] >= 0:
                kind = 1
                R[i] = e
            else:
                kind = 2
                s = np.max(np.abs(e))
                en = e/s
                k = None
                for j,r in enumerate(refs):
                    if np.max(np.abs(en-r)) <= 1e-10:
                        k = j
                        break
                if k is None:
                    k = len(refs)
                    if k >= 512:
                        raise RuntimeError("Too many groups")
                    refs.append(en)
                    members.append([])
                    u = np.maximum(en,0) @ hi + np.minimum(en,0) @ lo
                    hi[16+(l-1)*512+k] = max(0,u)
                members[k].append((n,i))
                cert[n+"_group"][l-1,i] = k
                cert[n+"_scale"][l-1,i] = s
                R[i,16+(l-1)*512+k] = s
            cert[n+"_kind"][l-1,i] = kind
        nextrep[n] = R
        print("Layer",l,n,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3),
              "positive lower margin", lower[lower>=0].min(initial=np.inf),
              "negative upper margin", upper[upper<=0].max(initial=-np.inf))
    rep = nextrep
    shared = sum(len({n for n,i in m})==2 for m in members)
    print("Layer",l,"groups",len(refs),"shared",shared,
          "A-only",sum(all(n=="A" for n,i in m) for m in members),
          "B-only",sum(all(n=="B" for n,i in m) for m in members))
    group_refs.extend(refs)
    np.savez(f"/work/layer{l}_algebra.npz", refs=np.array(refs),
             rep_A=rep["A"], rep_B=rep["B"], lo=lo, hi=hi,
             **{f"members_{j}":np.array([(0 if n=="A" else 1,i) for n,i in m])
                for j,m in enumerate(members)})
out = {}
for n in "AB":
    out[n] = W[f"{n}_W4"] @ rep[n]
    out[n][0,-1] += W[f"{n}_b4"][0]
diff = (out["A"]-out["B"])[0]
tol = 1e-9*(1+np.max(np.abs(out["A"])))
print("Output coefficient max difference:",np.max(np.abs(diff)),"allowed:",tol)
print("Non-negligible differences:",[(int(i),float(diff[i])) for i in np.flatnonzero(np.abs(diff)>tol)][:100])
np.savez("/work/algebra_expressions.npz",**expressions,out_A=out["A"],out_B=out["B"])
answer = {"verdict":np.array([1.]),"x":np.zeros(16)}
for n in "AB":
    for name in ("kind","group","scale"):
        answer[n.lower()+"_"+name] = cert[n+"_"+name]
np.savez("/work/certificate_attempt.npz",**answer)
