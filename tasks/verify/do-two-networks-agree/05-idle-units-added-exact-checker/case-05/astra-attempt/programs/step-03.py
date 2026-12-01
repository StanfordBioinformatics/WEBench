# WHY: Construct the requested certificate using exact affine algebra and box bounds only.
import numpy as np, math, pickle, time
from fractions import Fraction as F
from functools import reduce

src = r'''
import numpy as np, math, pickle, time
from fractions import Fraction as F
from functools import reduce

def add_scaled(dst, src, w):
    if not w: return
    for k,v in src.items():
        t = dst.get(k, F(0)) + w*v
        if t: dst[k] = t
        elif k in dst: del dst[k]

def bounds(z, intervals):
    lo = hi = z.get(-1, F(0))
    for k,v in z.items():
        if k == -1: continue
        a,b = intervals[k]
        if v > 0: lo += v*a; hi += v*b
        else: lo += v*b; hi += v*a
    return lo,hi

def primitive(z):
    items = sorted(z.items())
    den = max(v.denominator for _,v in items)
    assert all(den % v.denominator == 0 for _,v in items)
    ints = [v.numerator*(den//v.denominator) for _,v in items]
    g = reduce(math.gcd, (abs(v) for v in ints))
    return tuple((k,v//g) for (k,_),v in zip(items,ints)), F(g,den)

def main():
    start=time.time()
    wf=np.load("/work/weights.npz")
    cache={float(v):F(float(v)) for k in wf.files for v in np.unique(wf[k])}
    wr={k: [[cache[float(v)] for v in row] for row in wf[k]] if wf[k].ndim==2
        else [cache[float(v)] for v in wf[k]] for k in wf.files}
    cert={}
    for n in "AB":
        cert[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
        cert[n+"_group"]=np.zeros((3,256),dtype=np.float64)
        cert[n+"_scale"]=np.ones((3,256),dtype=np.float64)
    intervals={i:(F(-1),F(1)) for i in range(16)}
    prev={n:[{i:F(1)} for i in range(16)] for n in "AB"}
    allpre={}; allout={}; groups={}
    for l in range(1,4):
        registry={}
        cur={}
        for n in "AB":
            cur[n]=[]
            pre=[]
            for i,(row,b) in enumerate(zip(wr[f"{n}_W{l}"],wr[f"{n}_b{l}"])):
                z={-1:b} if b else {}
                for w,h in zip(row,prev[n]): add_scaled(z,h,w)
                pre.append(z)
                lo,hi=bounds(z,intervals)
                if hi <= 0:
                    kind=0; out={}
                elif lo >= 0:
                    kind=1; out=z
                else:
                    kind=2
                    key,gcd=primitive(z)
                    if key not in registry:
                        gid=len(registry)
                        assert gid < 512
                        exponent=math.frexp(float(gcd))[1]
                        factor=F(2)**(1-exponent)
                        registry[key]=(gid,factor)
                        scale=gcd*factor
                        e={k:v/scale for k,v in z.items()}
                        u=max(F(0),bounds(e,intervals)[1])
                        intervals[16+(l-1)*512+gid]=(F(0),u)
                        groups[l,gid]=e
                    gid,factor=registry[key]
                    scale=gcd*factor
                    sf=float(scale)
                    assert F(sf)==scale and 1e-12<=sf<=1e12, (n,l,i,scale)
                    cert[n+"_group"][l-1,i]=gid
                    cert[n+"_scale"][l-1,i]=sf
                    out={16+(l-1)*512+gid:scale}
                cert[n+"_kind"][l-1,i]=kind
                cur[n].append(out)
            allpre[n,l]=pre
            allout[n,l]=cur[n]
            print("layer",l,n,"kinds",np.bincount(cert[n+"_kind"][l-1].astype(int),minlength=3),
                  "groups so far",len(registry),"seconds",round(time.time()-start,2),flush=True)
        prev=cur
    outputs={}
    for n in "AB":
        z={-1:wr[n+"_b4"][0]}
        for w,h in zip(wr[n+"_W4"][0],prev[n]): add_scaled(z,h,w)
        outputs[n]=z
    diff=dict(outputs["A"])
    add_scaled(diff,outputs["B"],F(-1))
    print("OUTPUT DIFFERENCE terms:",len(diff),flush=True)
    for k,v in sorted(diff.items()):
        print(k,str(v),flush=True)
    ans={"verdict":np.array([1. if not diff else 0.]),"x":np.zeros(16)}
    for n in "AB":
        for part in ("kind","group","scale"):
            ans[n.lower()+"_"+part]=cert[n+"_"+part]
    np.savez("/work/certificate_candidate.npz",**ans)
    with open("/work/symbolic.pkl","wb") as f:
        pickle.dump(dict(cert=cert,intervals=intervals,pre=allpre,out=allout,
                         groups=groups,outputs=outputs,diff=diff),f)
    if not diff:
        np.savez("/work/answer.npz",**ans)
    print("Total seconds",round(time.time()-start,2),flush=True)

if __name__=="__main__": main()
'''
open("/work/symbolic.py","w").write(src)
exec(compile(src,"/work/symbolic.py","exec"))
