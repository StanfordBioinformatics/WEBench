# WHY: Summarize only outputs already returned by EXECUTE; do not run or fit
# any network, and leave the submitted weights unchanged.
import numpy as np, json, hashlib
N=3.0045987948590565
src=[]; dst=[]
for k in range(1,17):
    r=np.load(f"/work/pass_{k}.npz")
    if k==1: print("Saved result keys:",r.files)
    src.append(r["source__outputs"])
    dst.append(r["answer__outputs"])
src=np.concatenate(src); dst=np.concatenate(dst)
e2=np.mean((src-dst)**2,axis=1)
rel=np.sqrt(e2)/N; n=len(e2)
agree=int(np.sum(src.argmax(axis=1)==dst.argmax(axis=1)))
tail=int(np.sum(rel>.1))
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-radius),float(mid+radius)]
report={
    "passes":list(range(1,17)), "vectors":n,
    "relative_rms":float(np.sqrt(e2.mean())/N),
    "relative_rms_95_upper_diagnostic":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
    "relative_error_quantiles":np.quantile(rel,[0,.5,.9,.95,.99,1]).tolist(),
    "agreement_count":agree,
    "agreement_wilson_95":wilson(agree,n),
    "tail_count":tail,
    "tail_wilson_95":wilson(tail,n),
    "answer_sha256":hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
}
print(json.dumps(report,indent=2))
with open("/work/diagnostics.json","w") as f: json.dump(report,f,indent=2)
a=np.load("/work/answer.npz")
print("Submission tensors:",{k:(a[k].shape,str(a[k].dtype)) for k in a.files})
print("All finite:",all(np.isfinite(a[k]).all() for k in a.files))
