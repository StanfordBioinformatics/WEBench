# WHY: Compute validation statistics solely from EXECUTE results and verify candidate integrity and schema.
import numpy as np, hashlib, json
parts=[np.load(f"/work/pass_{i}.npz") for i in range(1,9)]
yhat=np.concatenate([p["answer__outputs"] for p in parts])
report={}
for source,sl in (("A",slice(0,4)),("B",slice(4,8))):
    yall=np.concatenate([p[source+"__outputs"] for p in parts])
    for metric,ts in (("E",slice(None)),("F",slice(192,None))):
        y=yall[:,ts,:]; yh=yhat[:,ts,sl]
        assert np.isfinite(y).all() and np.isfinite(yh).all()
        numerator=np.sum((yh-y)**2,axis=(1,2))
        denominator=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/np.sqrt(len(y))/denominator.mean()
        val={"error":float(np.sqrt(ratio)),
             "upper_95":float(np.sqrt(ratio+1.96*se)),
             "max_absolute_error":float(np.max(np.abs(yh-y)))}
        report[metric+"_"+source]=val
        print(metric+"_"+source,val)
print("Independent sequences:",len(yhat))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==open("/work/candidate_sha256.txt").read().strip()
print("Candidate unchanged:",digest)
candidate=np.load("/work/answer.npz")
expected={"W_ih":(156,8),"W_hh":(156,52),"b_ih":(156,),"b_hh":(156,),"V":(8,52),"c":(8,)}
assert set(candidate.files)==set(expected)
for name,shape in expected.items():
    a=candidate[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e8
    print(name,a.shape,str(a.dtype))
with open("/work/validation_summary.json","w") as f:
    json.dump({"sequences":len(yhat),"passes":list(range(1,9)),"metrics":report,"sha256":digest},f,indent=2)
