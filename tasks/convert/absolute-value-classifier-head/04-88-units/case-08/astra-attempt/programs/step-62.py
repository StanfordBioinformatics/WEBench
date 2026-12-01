# WHY: Finalize the unchanged selected candidate and summarize only saved EXECUTE results.
import numpy as np, shutil, hashlib, json
N=3.0045987948590565
f=np.load("/work/contrast_validation_152.npz")
src=[f["source"]];out=[f["candidate"]]
for p in range(47,51):
    z=np.load(f"/work/pass_{p}.npz")
    src.append(z["source__outputs"]);out.append(z["candidate_contrast__outputs"])
src=np.concatenate(src);out=np.concatenate(out)
e2=np.mean((out-src)**2,axis=1);n=len(e2)
agree=int(np.count_nonzero(out.argmax(1)==src.argmax(1)))
tail=int(np.count_nonzero(e2>(.1*N)**2))
def wilson(k,n):
    z=1.96;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]
report={"n":n,"relative_RMS":float(np.sqrt(e2.mean())/N),
        "relative_RMS_95_upper":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
        "agreement_count":agree,"agreement_Wilson":wilson(agree,n),
        "tail_count":tail,"tail_Wilson":wilson(tail,n),
        "max_relative_error":float(np.sqrt(e2.max())/N)}
shutil.copyfile("/work/candidate_contrast.npz","/work/answer.npz")
a=np.load("/work/answer.npz")
assert set(a.files)=={"V","d","C","e"}
expected={"V":(88,128),"d":(88,),"C":(12,88),"e":(12,)}
for key,shape in expected.items():
    assert a[key].shape==shape and a[key].dtype==np.float64
    assert np.all(np.isfinite(a[key])) and np.max(np.abs(a[key]))<=1e12
z=np.load("/work/source_arrays.npz");F=a["V"][-11:]
lower=np.maximum(F,0)@z["lo"]+np.minimum(F,0)@z["hi"]+a["d"][-11:]
print(json.dumps(report,indent=2))
print("last 11 unit box lower bounds",lower)
print("maximum entry magnitude",max(np.max(np.abs(a[k])) for k in a.files))
print("answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/final_measurements.json","w") as f:json.dump(report,f,indent=2)
