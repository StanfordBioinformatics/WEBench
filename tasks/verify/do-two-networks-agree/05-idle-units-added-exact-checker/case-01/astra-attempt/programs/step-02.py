# WHY: Build and verify a whole-box symbolic equivalence certificate using exact arithmetic, without evaluating at inputs.
import numpy as np, math, pickle, time
from fractions import Fraction
from functools import reduce

source = r'''
import numpy as np, math, pickle
from fractions import Fraction
from functools import reduce

def dyadic_array(a):
    vals = [float(v).as_integer_ratio() for v in a.ravel()]
    p = max((d.bit_length()-1 for n,d in vals), default=0)
    out = np.array([n << (p-(d.bit_length()-1)) for n,d in vals], dtype=object).reshape(a.shape)
    return out,p

def pow2(q):
    return Fraction(1 << q) if q >= 0 else Fraction(1, 1 << (-q))

def bounds_int(Z, bounds):
    p = max(max(lo.denominator.bit_length()-1, hi.denominator.bit_length()-1) for lo,hi in bounds)
    lo = np.array([int(a * (1<<p)) for a,b in bounds], dtype=object)
    hi = np.array([int(b * (1<<p)) for a,b in bounds], dtype=object)
    pos, neg = np.maximum(Z,0), np.minimum(Z,0)
    return pos@lo + neg@hi, pos@hi + neg@lo, p

def build(weights):
    H = np.zeros((16,17), dtype=object)
    H[:,1:] = np.eye(16, dtype=object)
    ph = 0
    bounds = [(Fraction(1),Fraction(1))] + [(Fraction(-1),Fraction(1))]*16
    labels = ["const"] + [("x",i) for i in range(16)]
    kinds = np.zeros((2,3,256), dtype=np.float64)
    groups = np.zeros_like(kinds)
    scales = np.ones_like(kinds)
    history = []
    for l in range(1,4):
        zs, pzs = [], []
        for n,net in enumerate(("A","B")):
            wi,pw = dyadic_array(weights[f"{net}_W{l}"])
            bi,pb = dyadic_array(weights[f"{net}_b{l}"])
            old = H if l==1 else H[n*256:(n+1)*256]
            z = wi @ old
            pz = max(pw+ph,pb)
            z *= 1 << (pz-pw-ph)
            z[:,0] += bi * (1 << (pz-pb))
            zs.append(z); pzs.append(pz)
        pz = max(pzs)
        Z = np.vstack([z * (1 << (pz-p)) for z,p in zip(zs,pzs)])
        low, high, pu = bounds_int(Z, bounds)
        lookup, ginfo, rows = {}, [], []
        new_bounds, new_labels = list(bounds), list(labels)
        for j in range(512):
            n,i = divmod(j,256)
            if high[j] <= 0:
                kind = 0
            elif low[j] >= 0:
                kind = 1
            else:
                kind = 2
                z = Z[j]
                gcd = reduce(math.gcd, (abs(int(v)) for v in z if v), 0)
                key = tuple(int(v)//gcd for v in z)
                if key not in lookup:
                    k = len(ginfo)
                    lookup[key] = k
                    q = gcd.bit_length()-1-pz
                    sf = Fraction(gcd,1<<pz) / pow2(q)
                    ub = Fraction(int(high[j]), 1 << (pz+pu)) / sf
                    ginfo.append(dict(key=key,q=q,first=j,upper=ub))
                    new_bounds.append((Fraction(0),ub))
                    new_labels.append(("g",l,k))
                k = lookup[key]
                sf = Fraction(gcd,1<<pz) / pow2(ginfo[k]["q"])
                s = float(sf)
                assert Fraction(s)==sf and 1e-12<=s<=1e12
                groups[n,l-1,i] = k
                scales[n,l-1,i] = s
                rows.append((j,k,sf))
            kinds[n,l-1,i] = kind
        pnext = max([pz] + [s.denominator.bit_length()-1 for j,k,s in rows])
        Hnext = np.zeros((512,len(new_bounds)), dtype=object)
        for j in range(512):
            n,i=divmod(j,256)
            if kinds[n,l-1,i] == 1:
                Hnext[j,:Z.shape[1]] = Z[j] * (1 << (pnext-pz))
        for j,k,s in rows:
            Hnext[j,len(bounds)+k] = int(s * (1<<pnext))
        print("layer",l,"kinds A/B",[np.bincount(kinds[n,l-1].astype(int),minlength=3).tolist() for n in range(2)],
              "groups",len(ginfo),"Z exponent",pz,"H exponent",pnext,
              "group scale range", min([float(s) for j,k,s in rows],default=1), max([float(s) for j,k,s in rows],default=1), flush=True)
        history.append(dict(Z=Z,pz=pz,lo=low,hi=high,pu=pu,
                            bounds=bounds,labels=labels,ginfo=ginfo,
                            H=Hnext,ph=pnext))
        H,ph,bounds,labels = Hnext,pnext,new_bounds,new_labels
    outputs=[]
    for n,net in enumerate(("A","B")):
        wi,pw = dyadic_array(weights[f"{net}_W4"])
        bi,pb = dyadic_array(weights[f"{net}_b4"])
        out = (wi @ H[n*256:(n+1)*256])[0]
        po = max(pw+ph,pb)
        out *= 1 << (po-pw-ph)
        out[0] += int(bi[0]) * (1 << (po-pb))
        outputs.append((out,po))
    po=max(p for v,p in outputs)
    diff=outputs[0][0]*(1<<(po-outputs[0][1]))-outputs[1][0]*(1<<(po-outputs[1][1]))
    print("output difference nonzero terms",sum(v!=0 for v in diff),"denominator exponent",po, flush=True)
    for label,v in zip(labels,diff):
        if v:
            print(label, str(Fraction(int(v),1<<po)), flush=True)
    return dict(kinds=kinds,groups=groups,scales=scales,history=history,
                labels=labels,bounds=bounds,diff=diff,pdiff=po,outputs=outputs)
'''
open("/work/symbolic.py","w").write(source)
exec(source)
t=time.time()
data=build(np.load("/work/weights.npz"))
pickle.dump(data,open("/work/symbolic.pkl","wb"))
print("elapsed",time.time()-t)
equal=all(v==0 for v in data["diff"])
np.savez("/work/answer.npz",verdict=np.array([float(equal)]),x=np.zeros(16),
         a_kind=data["kinds"][0],a_group=data["groups"][0],a_scale=data["scales"][0],
         b_kind=data["kinds"][1],b_group=data["groups"][1],b_scale=data["scales"][1])
print("Provisional certificate equality:",equal)
