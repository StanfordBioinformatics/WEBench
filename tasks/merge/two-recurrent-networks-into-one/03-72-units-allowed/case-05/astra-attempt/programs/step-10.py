# WHY: Summarize held-out EXECUTE measurements and verify file integrity without modifying any weights.
import numpy as np
import hashlib
P=[np.load(f"/work/pass_{i}.npz") for i in range(1,5)]
pred=np.concatenate([p["answer__outputs"] for p in P])
summary={}
for k,s in enumerate(("A","B")):
    truth=np.concatenate([p[s+"__outputs"] for p in P])
    for metric,start in (("E",0),("F",192)):
        y=truth[:,start:]
        yh=pred[:,start:,4*k:4*k+4]
        mu=y.mean(axis=(0,1))
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        summary[f"{metric}_{s}"]=(float(np.sqrt(ratio)),float(upper))
        print(f"{metric}_{s}: NRMSE={np.sqrt(ratio):.9f}; 95% upper={upper:.9f}; n={len(num)}")
print("All measured upper bounds below 0.05:",all(v[1]<.05 for v in summary.values()))
S=np.load("/work/sources.npz")
print("Sources unchanged:",all(np.array_equal(S[k],W[k]) for k in S.files))
N=np.load("/work/answer.npz")
shapes={"W_ih":(216,8),"W_hh":(216,72),"b_ih":(216,),"b_hh":(216,),"V":(8,72),"c":(8,)}
assert set(N.files)==set(shapes)
for key,shape in shapes.items():
    a=N[key]
    assert a.shape==shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e8
print("Tensor entries:",sum(N[k].size for k in N.files))
print("All validation outputs finite:",bool(np.all(np.isfinite(pred))))
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
