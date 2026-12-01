# WHY: Construct and algebraically test a certificate over the entire input box; no pointwise network evaluation.
import numpy as np

code = r'''
import numpy as np

D = 1 + 16 + 3*512
def build(weights, verbose=True):
    lo = np.zeros(D); hi = np.zeros(D)
    lo[0] = hi[0] = 1
    lo[1:17] = -1; hi[1:17] = 1
    initial = np.zeros((16,D))
    initial[:,1:17] = np.eye(16)
    prev = {"A":initial.copy(), "B":initial.copy()}
    cert = {}
    for n in ["A","B"]:
        cert[n+"_kind"] = np.zeros((3,256))
        cert[n+"_group"] = np.zeros((3,256))
        cert[n+"_scale"] = np.ones((3,256))
    state = {"lo0":lo.copy(), "hi0":hi.copy()}
    for l in range(1,4):
        refs=[]; pivots=[]; normkeys={}
        users=[]
        nextprev={}
        for n in ["A","B"]:
            pre = weights[f"{n}_W{l}"] @ prev[n]
            pre[:,0] += weights[f"{n}_b{l}"]
            out = np.zeros_like(pre)
            lower = np.maximum(pre,0)@lo + np.minimum(pre,0)@hi
            upper = np.maximum(pre,0)@hi + np.minimum(pre,0)@lo
            for i,e in enumerate(pre):
                if upper[i] <= 0:
                    kind=0
                elif lower[i] >= 0:
                    kind=1
                    out[i]=e
                else:
                    kind=2
                    p=int(np.argmax(np.abs(e)))
                    mag=abs(e[p])
                    key=np.round(e/mag, 12).tobytes()
                    k=normkeys.get(key)
                    if k is not None:
                        scale=e[pivots[k]]/refs[k][pivots[k]]
                        if scale <= 0 or not np.array_equal(e/scale,refs[k]):
                            err=np.max(np.abs(e/scale-refs[k])) if scale>0 else np.inf
                            if err > 1e-12*(1+np.max(np.abs(refs[k]))):
                                k=None
                    if k is None:
                        # Exact dyadic normalization for a group's first representative.
                        scale=float(2.**np.floor(np.log2(mag)))
                        k=len(refs)
                        refs.append(e/scale)
                        pivots.append(p)
                        normkeys[key]=k
                        users.append([])
                        if k >= 512:
                            raise RuntimeError("Too many groups")
                        j=17+(l-1)*512+k
                        hi[j]=max(0., np.maximum(refs[k],0)@hi + np.minimum(refs[k],0)@lo)
                    users[k].append((n,i))
                    cert[n+"_group"][l-1,i]=k
                    cert[n+"_scale"][l-1,i]=scale
                    out[i,17+(l-1)*512+k]=scale
                cert[n+"_kind"][l-1,i]=kind
            nextprev[n]=out
            state[f"{n}_pre{l}"]=pre
            state[f"{n}_out{l}"]=out
            state[f"{n}_lower{l}"]=lower
            state[f"{n}_upper{l}"]=upper
        prev=nextprev
        state[f"refs{l}"]=np.array(refs)
        state[f"lo{l}"]=lo.copy()
        state[f"hi{l}"]=hi.copy()
        if verbose:
            print("Layer",l,"groups",len(refs),
                  "shared",sum(len(set(n for n,i in u))==2 for u in users),
                  "single-network",[(k,u) for k,u in enumerate(users) if len(set(n for n,i in u))==1])
            for n in ["A","B"]:
                print(n,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3))
    outputs={}
    for n in ["A","B"]:
        e=(weights[n+"_W4"]@prev[n])[0]
        e[0]+=weights[n+"_b4"][0]
        outputs[n]=e
        state[n+"_output"]=e
    diff=outputs["A"]-outputs["B"]
    if verbose:
        nz=np.where(diff != 0)[0]
        print("Output difference max",np.max(np.abs(diff)),"nonzero",len(nz))
        print("Difference coefficients",[(int(j),float(diff[j])) for j in nz])
        print("Output tolerance",1e-9*(1+np.max(np.abs(outputs["A"]))))
    return cert,state
'''
open("/work/algebra.py","w").write(code)
exec(code)
weights=np.load("/work/weights.npz")
cert,state=build(weights)
np.savez("/work/certificate_work.npz",**cert)
np.savez("/work/algebra_state.npz",**state)
