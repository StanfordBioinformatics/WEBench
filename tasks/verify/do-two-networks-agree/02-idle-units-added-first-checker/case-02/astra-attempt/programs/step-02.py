# WHY: Construct the proposed certificate by symbolic affine substitution and box bounds,
# without evaluating hidden activations or outputs at any particular input.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np
W = dict(np.load("/work/weights.npz"))
D = 16 + 3*512 + 1
lo = np.zeros(D); hi = np.zeros(D)
lo[:16] = -1; hi[:16] = 1
lo[-1] = hi[-1] = 1
initial = np.zeros((16, D)); initial[np.arange(16),np.arange(16)] = 1
H = {"A": initial.copy(), "B": initial.copy()}
cert = {f"{n}_{t}": (np.ones((3,256)) if t=="scale" else np.zeros((3,256)))
        for n in ("a","b") for t in ("kind","group","scale")}
saved = {}
for l in range(1,4):
    reps, norms, pivots, memberships = [], [], [], []
    for n in ("A","B"):
        pre = W[f"{n}_W{l}"] @ H[n]
        pre[:,-1] += W[f"{n}_b{l}"]
        lb = np.maximum(pre,0)@lo + np.minimum(pre,0)@hi
        ub = np.maximum(pre,0)@hi + np.minimum(pre,0)@lo
        newH = np.zeros((256,D))
        for i,c in enumerate(pre):
            if ub[i] <= 0:
                kind = 0
            elif lb[i] >= 0:
                kind = 1
                newH[i] = c
            else:
                kind = 2
                m = np.max(np.abs(c))
                canon = c/m
                group = None
                for k, norm in enumerate(norms):
                    if np.max(np.abs(canon-norm)) <= 1e-12:
                        s = c[pivots[k]] / reps[k][pivots[k]]
                        if s > 0 and np.max(np.abs(c/s-reps[k])) <= 1e-11*(1+np.max(np.abs(reps[k]))):
                            group = k
                            break
                if group is None:
                    group = len(reps)
                    if group >= 512:
                        raise RuntimeError("too many groups")
                    s = float(2.0**np.floor(np.log2(m)))
                    e = c/s
                    reps.append(e)
                    norms.append(canon)
                    pivots.append(int(np.argmax(np.abs(e))))
                    memberships.append([])
                    eub = np.maximum(e,0)@hi + np.minimum(e,0)@lo
                    hi[16+(l-1)*512+group] = max(0,eub)
                memberships[group].append((n,i))
                cert[n.lower()+"_group"][l-1,i] = group
                cert[n.lower()+"_scale"][l-1,i] = s
                newH[i,16+(l-1)*512+group] = s
            cert[n.lower()+"_kind"][l-1,i] = kind
        H[n] = newH
        saved[f"{n}_pre{l}"] = pre
        saved[f"{n}_H{l}"] = newH
        saved[f"{n}_lb{l}"] = lb
        saved[f"{n}_ub{l}"] = ub
        print(n,l,"kinds",np.bincount(cert[n.lower()+"_kind"][l-1].astype(int),minlength=3),
              "bounds range",lb.min(),ub.max())
    saved[f"reps{l}"] = np.array(reps)
    shared = sum(len(set(n for n,i in members))==2 for members in memberships)
    print("layer",l,"groups",len(reps),"shared",shared,
          "A only",sum(all(n=="A" for n,i in ms) for ms in memberships),
          "B only",sum(all(n=="B" for n,i in ms) for ms in memberships))
outs = {}
for n in ("A","B"):
    outs[n] = (W[f"{n}_W4"]@H[n])[0]
    outs[n][-1] += W[f"{n}_b4"][0]
    saved[n+"_out"] = outs[n]
diff = outs["A"]-outs["B"]
tol = 1e-9*(1+np.max(np.abs(outs["A"])))
print("output expression max difference",np.max(np.abs(diff)),"tolerance",tol,
      "nonzero difference coefficients",np.count_nonzero(diff))
inds = np.flatnonzero(np.abs(diff)>tol)
print("large residuals",list(zip(inds.tolist(),diff[inds].tolist()))[:60])
saved["lo"] = lo; saved["hi"] = hi
np.savez("/work/symbolic.npz",**saved)
np.savez("/work/certificate.npz",**cert)
'''
Path("/work/certify.py").write_text(code)
exec(compile(code, "/work/certify.py", "exec"))
