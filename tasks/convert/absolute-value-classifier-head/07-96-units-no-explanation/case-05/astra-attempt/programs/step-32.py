# WHY: Audit saved EXECUTE results and the submission file; no network execution or weight fitting.
import numpy as np, json, hashlib
N=2.821890796522425
src=[]; tgt=[]
for k in range(1,27):
    r=np.load(f"/work/pass_{k}.npz")
    src.append(r["source__outputs"])
    tgt.append(r["moment_r4_drop__outputs"] if k<=4 else r["answer__outputs"])
src=np.concatenate(src); tgt=np.concatenate(tgt)
n=len(src)
err2=np.mean((tgt-src)**2,axis=1)
rel=np.sqrt(err2)/N
agree=src.argmax(1)==tgt.argmax(1)
tail=rel>.1
def wilson(k,n,z=1.96):
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]
metrics={
    "samples":n,
    "passes":"1-26; primary only for reported metrics",
    "relative_RMS":float(np.sqrt(err2.mean())/N),
    "relative_RMS_95_upper_using_validation_n":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    "maximum_relative_error":float(rel.max()),
    "relative_error_quantiles":dict(zip(["0","50","90","95","99","100"],
        map(float,np.quantile(rel,[0,.5,.9,.95,.99,1])))),
    "class_agreements":int(agree.sum()),
    "agreement_Wilson_95":wilson(int(agree.sum()),n),
    "tail_exceedances":int(tail.sum()),
    "tail_Wilson_95":wilson(int(tail.sum()),n),
}
print(json.dumps(metrics,indent=2))
with open("/work/validation_report.json","w") as f: json.dump(metrics,f,indent=2)
ans=np.load("/work/answer.npz"); primary=np.load("/work/moment_r4_drop.npz")
assert set(ans.files)=={"V","d","C","e"}
for k,shape in {"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}.items():
    x=ans[k]
    assert x.shape==shape and x.dtype==np.float64
    assert np.all(np.isfinite(x)) and np.max(np.abs(x))<=1e12
    assert np.array_equal(x,primary[k])
    print(k,x.shape,str(x.dtype),"max magnitude",float(np.max(np.abs(x))))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
print("These are calibration measurements, not results on the hidden grading set.")
