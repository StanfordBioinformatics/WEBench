# WHY: Search only weight quantization identities, not network behavior, to identify a possible checkpoint interpolation scale.
import numpy as np
D=np.load("/work/heads.npz")
B,DB=D["B"],D["DBs"]
records=[]
for alpha in np.arange(0.05,4.0001,0.001):
    delta=DB[2]/alpha
    for typ,x in [(0,B+delta),(1,delta)]:
        xf=x.astype(np.float32)
        err=np.abs(x-xf.astype(np.float64))
        ulp=np.abs(np.spacing(xf)).astype(np.float64)
        score=np.mean(err/np.maximum(ulp,1e-30))
        frac=np.mean(err<1e-12)
        records.append((score,frac,alpha,typ,np.max(err)))
for typ in [0,1]:
    rr=[r for r in records if r[3]==typ]
    print("type",typ,"best average fractional quantization error")
    for r in sorted(rr)[:12]: print(r)
    print("type",typ,"most near-exact entries")
    for r in sorted(rr,key=lambda r:-r[1])[:12]: print(r)
