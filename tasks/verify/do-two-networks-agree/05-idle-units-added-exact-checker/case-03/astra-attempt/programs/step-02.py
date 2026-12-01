# WHY: Construct an exact, layer-by-layer algebraic certificate using integer
# coefficients for dyadic affine expressions; no network is evaluated at a point.
import numpy as np, math, pickle, time
from fractions import Fraction
np.savez("/work/weights.npz", **W)
script = r'''
import numpy as np, math, pickle, time
from fractions import Fraction

def integer_arrays(arrays):
    q = max(float(v).as_integer_ratio()[1].bit_length()-1
            for a in arrays for v in a.flat)
    den = 1 << q
    out = []
    for a in arrays:
        out.append(np.array([int(Fraction(float(v))*den) for v in a.flat],
                            dtype=object).reshape(a.shape))
    return out, den

def build(W):
    t = time.time()
    cert = {}
    for n in "AB":
        cert[n+"_kind"] = np.zeros((3,256), dtype=np.float64)
        cert[n+"_group"] = np.zeros((3,256), dtype=np.float64)
        cert[n+"_scale"] = np.ones((3,256), dtype=np.float64)
    labels = [("const",)] + [("x",j) for j in range(16)]
    upper = [None]*17
    H = {n: np.zeros((16,17),dtype=object) for n in "AB"}
    for n in "AB":
        for i in range(16):
            H[n][i,1+i] = 1
    denprev = 1
    history = []
    for l in range(1,4):
        mats, dw = integer_arrays([W[n+v+str(l)] for n in "AB" for v in ["_W","_b"]])
        den = denprev*dw
        Z = {}
        for ni,n in enumerate("AB"):
            Z[n] = mats[2*ni] @ H[n]
            Z[n][:,0] += mats[2*ni+1]*denprev
        groups = {}
        reps = []
        group_upper = []
        unitdata = {}
        bounds = {}
        for n in "AB":
            unitdata[n] = []
            bounds[n] = []
            for i,z in enumerate(Z[n]):
                radius = sum(abs(int(v)) for v in z[1:17])
                lo,hi = int(z[0])-radius, int(z[0])+radius
                for c,u in zip(z[17:],upper[17:]):
                    c = int(c)
                    if c < 0: lo += c*u
                    elif c > 0: hi += c*u
                bounds[n].append((lo,hi))
                if hi <= 0:
                    kind,g,s = 0,0,1
                elif lo >= 0:
                    kind,g,s = 1,0,1
                else:
                    kind = 2
                    gcd = math.gcd(*(int(v) for v in z))
                    key = tuple(int(v)//gcd for v in z)
                    if key not in groups:
                        groups[key] = len(groups)
                        reps.append(key)
                        assert hi % gcd == 0
                        group_upper.append(max(0,hi//gcd))
                    g = groups[key]
                    s = gcd
                    f = float(Fraction(s,den))
                    assert Fraction(f) == Fraction(s,den), ("inexact scale",n,l,i)
                    assert 1e-12 <= f <= 1e12, ("scale range",n,l,i,f)
                    cert[n+"_scale"][l-1,i] = f
                cert[n+"_kind"][l-1,i] = kind
                cert[n+"_group"][l-1,i] = g
                unitdata[n].append((kind,g,s))
        assert len(groups) <= 512
        width = len(labels)
        newH = {}
        for n in "AB":
            h = np.zeros((256,width+len(groups)),dtype=object)
            for i,(kind,g,s) in enumerate(unitdata[n]):
                if kind == 1: h[i,:width] = Z[n][i]
                elif kind == 2: h[i,width+g] = s
            newH[n] = h
        history.append(dict(layer=l, labels=labels.copy(), Z=Z, den=den,
                            reps=reps, bounds=bounds, unitdata=unitdata,
                            group_upper=group_upper))
        labels += [("g",l,g) for g in range(len(groups))]
        upper += group_upper
        H, denprev = newH,den
        print("layer",l,"groups",len(groups),"den exponent",den.bit_length()-1,
              "kinds", {n:np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3).tolist()
                        for n in "AB"},
              "seconds",round(time.time()-t,2), flush=True)
    mats,dw = integer_arrays([W[n+v+"4"] for n in "AB" for v in ["_W","_b"]])
    outs = {}
    for ni,n in enumerate("AB"):
        outs[n] = (mats[2*ni] @ H[n])[0]
        outs[n][0] += int(mats[2*ni+1][0])*denprev
    outden=denprev*dw
    diff=outs["A"]-outs["B"]
    nonzero=[(labels[j], str(Fraction(int(v),outden))) for j,v in enumerate(diff) if v]
    print("output difference nonzero entries:",len(nonzero))
    print(nonzero[:100])
    result=dict(cert=cert,history=history,H=H,labels=labels,upper=upper,
                den=denprev,outs=outs,outden=outden,diff=diff)
    with open("/work/symbolic.pkl","wb") as f: pickle.dump(result,f)
    if not nonzero:
        answer=dict(verdict=np.array([1.]),x=np.zeros(16))
        for n in "AB":
            for field in ["kind","group","scale"]:
                answer[n.lower()+"_"+field]=cert[n+"_"+field]
        np.savez("/work/answer.npz",**answer)
        print("Exact output identity: certificate saved.")
    return result

if __name__ == "__main__":
    W=dict(np.load("/work/weights.npz"))
    build(W)
'''
open("/work/build_certificate.py","w").write(script)
exec(compile(script,"/work/build_certificate.py","exec"),{"__name__":"__main__"})
