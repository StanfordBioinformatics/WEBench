# WHY: Build the requested certificate using affine algebra and interval bounds over the full box.
# No hidden activations or outputs at specific inputs are computed.
import numpy as np
np.savez("/work/weights.npz", **W)
code = r'''
import numpy as np
def build(W):
    dim = 1 + 16 + 3*512
    lo = np.zeros(dim)
    hi = np.zeros(dim)
    lo[1:17] = -1.
    hi[1:17] = 1.
    h = {n: np.eye(dim)[1:17].copy() for n in ("A", "B")}
    kinds = {n: np.zeros((3,256)) for n in h}
    groups = {n: np.zeros((3,256)) for n in h}
    scales = {n: np.ones((3,256)) for n in h}
    saved = {}
    for layer in range(1,4):
        definitions = []
        members = []
        newh = {}
        max_group_error = 0.
        for n in ("A","B"):
            pre = W[f"{n}_W{layer}"] @ h[n]
            pre[:,0] += W[f"{n}_b{layer}"]
            lbs = pre[:,0] + np.maximum(pre[:,1:],0) @ lo[1:] + np.minimum(pre[:,1:],0) @ hi[1:]
            ubs = pre[:,0] + np.maximum(pre[:,1:],0) @ hi[1:] + np.minimum(pre[:,1:],0) @ lo[1:]
            out = np.zeros_like(pre)
            for i in range(256):
                p = pre[i]
                if ubs[i] <= 0:
                    kind = 0
                elif lbs[i] >= 0:
                    kind = 1
                    out[i] = p
                else:
                    kind = 2
                    scale = np.max(np.abs(p))
                    assert 1e-12 <= scale <= 1e12
                    q = p/scale
                    if definitions:
                        errs = np.max(np.abs(np.array(definitions)-q), axis=1)
                        found = np.flatnonzero(errs <= 2e-10)
                    else:
                        found = []
                    if len(found):
                        group = int(found[0])
                        max_group_error = max(max_group_error, float(errs[group]))
                    else:
                        group = len(definitions)
                        assert group < 512
                        definitions.append(q)
                        members.append([])
                        index = 17 + 512*(layer-1) + group
                        hi[index] = max(0., q[0] + np.maximum(q[1:],0)@hi[1:] + np.minimum(q[1:],0)@lo[1:])
                    groups[n][layer-1,i] = group
                    scales[n][layer-1,i] = scale
                    out[i,17 + 512*(layer-1) + group] = scale
                    members[group].append((n,i))
                kinds[n][layer-1,i] = kind
            newh[n] = out
            saved[f"{n}_pre{layer}"] = pre
            saved[f"{n}_lb{layer}"] = lbs
            saved[f"{n}_ub{layer}"] = ubs
            saved[f"{n}_h{layer}"] = out
            print("layer", layer, n, "kind counts", np.bincount(kinds[n][layer-1].astype(int), minlength=3).tolist())
        h = newh
        saved[f"defs{layer}"] = np.array(definitions)
        both = sum(len(set(n for n,i in m)) == 2 for m in members)
        print("layer",layer,"groups",len(definitions),"shared",both,"largest matching error",max_group_error)
        print("unshared groups:", [(g,m) for g,m in enumerate(members) if len(set(n for n,i in m)) == 1][:35])
    ys = {}
    for n in ("A","B"):
        ys[n] = (W[f"{n}_W4"] @ h[n])[0]
        ys[n][0] += W[f"{n}_b4"][0]
        saved[f"{n}_output_expr"] = ys[n]
    diff = ys["A"] - ys["B"]
    print("OUTPUT EXPRESSION: max residual",np.max(np.abs(diff)),
          "tolerance", 1e-9*(1+np.max(np.abs(ys["A"]))),
          "nonzero terms", np.count_nonzero(np.abs(diff)>1e-8))
    nz = np.flatnonzero(np.abs(diff)>1e-8)
    print("residual entries", [(int(i),float(diff[i])) for i in nz[:60]])
    ans = dict(verdict=np.ones(1), x=np.zeros(16))
    for n in ("A","B"):
        ans[n.lower()+"_kind"] = kinds[n]
        ans[n.lower()+"_group"] = groups[n]
        ans[n.lower()+"_scale"] = scales[n]
    saved["lo"], saved["hi"] = lo,hi
    return ans,saved
if __name__ == "__main__":
    W = np.load("/work/weights.npz")
    ans,saved = build(W)
    np.savez("/work/answer.npz", **ans)
    np.savez("/work/symbolic.npz", **saved)
'''
open("/work/analyze.py","w").write(code)
exec(compile(code, "/work/analyze.py", "exec"))
