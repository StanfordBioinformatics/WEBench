# WHY: Evaluate saved EXECUTE outputs using the specified error and confidence formulas; audit the unchanged submission.
import numpy as np, hashlib
sources={}
for p in ["A","B"]:
    sources[p]=np.concatenate([np.load(f"/work/pass_{i}.npz")[p+"__outputs"] for i in range(3,15)],axis=0)
yh=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(15,21)],axis=0)
assert yh.shape==(96,256,8) and np.isfinite(yh).all()
metrics={}
for ip,p in enumerate(["A","B"]):
    for lo,label in [(0,"E"),(192,"F")]:
        y=sources[p][:,lo:]; hat=yh[:,lo:,ip*4:(ip+1)*4]
        mu=y.mean(axis=(0,1))
        num=np.sum((hat-y)**2,axis=(1,2))
        den=np.sum((y-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        lower=np.sqrt(max(0,ratio-1.959963984540054*se))
        metrics[p+"_"+label]=np.array([np.sqrt(ratio),lower,upper])
        print(f"{label}_{p}: estimate={np.sqrt(ratio):.6f}, 95% interval=[{lower:.6f},{upper:.6f}]")
    print(p,"per-output full RMSE",np.sqrt(np.mean((yh[:,:,ip*4:(ip+1)*4]-sources[p])**2,axis=(0,1))))
D=np.load("/work/answer.npz")
expected={"W_ih":(132,8),"W_hh":(132,44),"b_ih":(132,),"b_hh":(132,),"V":(8,44),"c":(8,)}
assert set(D.files)==set(expected)
for k,shape in expected.items():
    assert D[k].shape==shape and D[k].dtype==np.float64
    assert np.isfinite(D[k]).all() and np.max(np.abs(D[k]))<=1e8
print("Parameter count",sum(D[k].size for k in D.files))
print("Candidate file SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
np.savez("/work/validation_metrics.npz",**metrics)
