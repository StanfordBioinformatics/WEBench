# WHY: Construct the proposed certificate using exact integer arithmetic on dyadic weights, without evaluating any input.
import numpy as np, math, pickle, time
from functools import reduce

src = r'''
import numpy as np, math
from functools import reduce

def integer_weights(w, b):
    vals = list(np.asarray(w).flat) + list(np.asarray(b).flat)
    pairs = [float(v).as_integer_ratio() for v in vals]
    q = max(d.bit_length()-1 for a,d in pairs)
    nums = [a << (q-(d.bit_length()-1)) for a,d in pairs]
    n = np.asarray(w).size
    return (np.array(nums[:n],dtype=object).reshape(np.asarray(w).shape),
            np.array(nums[n:],dtype=object).reshape(np.asarray(b).shape), q)

def bounds(v, lows, ups):
    lo = int(v[0]); hi = int(v[0])
    for j in range(1,len(v)):
        a = int(v[j])
        if a >= 0:
            lo += a*lows[j]; hi += a*ups[j]
        else:
            lo += a*ups[j]; hi += a*lows[j]
    return lo,hi

def construct(W, verbose=True):
    cert = {n:{"kind":np.zeros((3,256),dtype=np.float64),
               "group":np.zeros((3,256),dtype=np.float64),
               "scale":np.ones((3,256),dtype=np.float64)} for n in ("A","B")}
    names = ["constant"]+[("x",j) for j in range(16)]
    lows=[1]+[-1]*16; ups=[1]+[1]*16
    h0=np.zeros((16,17),dtype=object)
    for i in range(16): h0[i,i+1]=1
    H={n:(h0.copy(),0) for n in ("A","B")}
    records=[]; groups_all=[]
    for l in range(1,4):
        Z={}; info={}; groups=[]; lookup={}
        D=len(names)
        for n in ("A","B"):
            wi,bi,ew=integer_weights(W[f"{n}_W{l}"],W[f"{n}_b{l}"])
            h,eh=H[n]
            z=wi@h
            z[:,0] += bi*(1<<eh)
            Z[n]=(z,ew+eh)
            rows=[]
            for i in range(256):
                v=z[i]
                lo,hi=bounds(v,lows,ups)
                if hi<=0:
                    kind=0; k=0; s_num=0
                elif lo>=0:
                    kind=1; k=0; s_num=0
                else:
                    kind=2
                    gcd=reduce(math.gcd,(abs(int(a)) for a in v))
                    key=tuple(int(a)//gcd for a in v)
                    if key not in lookup:
                        k=len(groups)
                        assert k<512
                        lookup[key]=k
                        elo,ehi=bounds(key,lows,ups)
                        groups.append({"e":key,"u":max(0,ehi),"first":(n,i)})
                    else:
                        k=lookup[key]
                    s_num=gcd
                    scale=math.ldexp(float(gcd),-(ew+eh))
                    assert 1e-12<=scale<=1e12, (l,n,i,scale)
                    sa,sd=scale.as_integer_ratio()
                    assert sa*(1<<(ew+eh))==gcd*sd, ("inexact scale",l,n,i)
                    cert[n]["scale"][l-1,i]=scale
                cert[n]["kind"][l-1,i]=kind
                cert[n]["group"][l-1,i]=k
                rows.append((kind,k,s_num,lo,hi))
            info[n]=rows
        for k,g in enumerate(groups):
            names.append(("g",l,k)); lows.append(0); ups.append(g["u"])
        H={}
        for n in ("A","B"):
            z,ez=Z[n]
            h=np.zeros((256,len(names)),dtype=object)
            for i,(kind,k,s_num,lo,hi) in enumerate(info[n]):
                if kind==1: h[i,:D]=z[i]
                elif kind==2: h[i,D+k]=s_num
            H[n]=(h,ez)
            if verbose:
                counts=np.bincount(cert[n]["kind"][l-1].astype(int),minlength=3)
                print("layer",l,n,"kinds 0/1/2",counts.tolist(),"dyadic exponent",ez,flush=True)
        if verbose:
            print("layer",l,"shared group count",len(groups),
                  "group upper range",(min(g["u"] for g in groups),max(g["u"] for g in groups)) if groups else None,
                  flush=True)
        records.append({"Z":Z,"info":info,"oldD":D})
        groups_all.append(groups)
    O={}
    for n in ("A","B"):
        wi,bi,ew=integer_weights(W[f"{n}_W4"],W[f"{n}_b4"])
        h,eh=H[n]
        o=(wi@h)[0]
        o[0]+=int(bi[0])*(1<<eh)
        O[n]=(o,ew+eh)
    eout=max(O[n][1] for n in ("A","B"))
    diff=O["A"][0]*(1<<(eout-O["A"][1]))-O["B"][0]*(1<<(eout-O["B"][1]))
    return dict(cert=cert,names=names,lows=lows,ups=ups,H=H,records=records,groups=groups_all,O=O,diff=diff,diff_exp=eout)
'''
open("/work/symbolic.py","w").write(src)
exec(compile(src,"/work/symbolic.py","exec"))
W=np.load("/work/weights_copy.npz")
t=time.time()
res=construct(W)
with open("/work/symbolic_result.pkl","wb") as f: pickle.dump(res,f)
nz=np.flatnonzero(res["diff"])
print("Output difference has",len(nz),"nonzero symbolic coefficients.")
for j in nz[:30]:
    print(res["names"][j], int(res["diff"][j]),"/ 2^",res["diff_exp"])
print("Elapsed seconds",time.time()-t)
if not len(nz):
    ans={"verdict":np.array([1.]),"x":np.zeros(16)}
    for n,p in (("A","a"),("B","b")):
        for k,v in res["cert"][n].items(): ans[f"{p}_{k}"]=v
    np.savez("/work/answer.npz",**ans)
    print("Saved equality certificate.")
