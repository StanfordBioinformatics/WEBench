# WHY: Summarize only saved EXECUTE outputs and audit submitted tensors; no network is evaluated here.
import numpy as np, json, hashlib
N=2.696576195974192
sources=[]; targets=[]
for p in range(1,18):
    r=np.load(f"/work/pass_{p}.npz")
    sources.append(r["source__outputs"])
    targets.append(r["candidate_radius4__outputs"] if p<=2 else r["answer__outputs"])
src=np.concatenate(sources); out=np.concatenate(targets)
sq=np.mean((out-src)**2,axis=1)
err=np.sqrt(sq); n=len(err)
agree=int(np.sum(src.argmax(axis=1)==out.argmax(axis=1)))
tail=int(np.sum(err/N>0.1))
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]
stats={
    "n":n,
    "relative_RMS":float(np.sqrt(sq.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
    "max_relative_error":float(err.max()/N),
    "agreement_count":agree,
    "agreement_Wilson_95":wilson(agree,n),
    "tail_count":tail,
    "tail_Wilson_95":wilson(tail,n)
}
print(json.dumps(stats,indent=2))
a=np.load("/work/answer.npz"); s=np.load("/work/source_arrays.npz")
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(a.files)==set(expected)
for key,shape in expected.items():
    assert a[key].shape==shape and a[key].dtype==np.float64
    assert np.all(np.isfinite(a[key])) and np.max(np.abs(a[key]))<=1e12
    print(key,shape,"maximum magnitude",float(np.max(np.abs(a[key]))))
V=a["V"][84:]; d=a["d"][84:]
lower=np.maximum(V,0)@s["box_lo"]+np.minimum(V,0)@s["box_hi"]+d
print("Affine carrier certified lower bounds:",lower)
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/validation_summary.json","w") as f: json.dump(stats,f,indent=2)
