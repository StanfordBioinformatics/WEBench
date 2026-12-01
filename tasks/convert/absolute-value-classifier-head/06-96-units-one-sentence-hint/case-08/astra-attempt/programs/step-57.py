# WHY: Summarize EXECUTE results and certify tensor/domain properties without running either network.
import numpy as np
import hashlib, json
src=[]; dst=[]
for p in range(1,51):
    r=np.load(f"/work/pass_{p}.npz")
    src.append(r["source__outputs"]); dst.append(r["answer__outputs"])
src=np.concatenate(src); dst=np.concatenate(dst)
N=3.0045987948590565
err2=np.mean((dst-src)**2,axis=1)
n=len(err2)
agree=src.argmax(axis=1)==dst.argmax(axis=1)
tail=err2>(.1*N)**2
z=1.96
def wilson(k,n):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-radius),float(center+radius)]
metrics={
    "EXECUTE_passes":[1,50],
    "distinct_calibration_vectors":n,
    "relative_RMS":float(np.sqrt(err2.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(err2.mean()+z*err2.std(ddof=1)/np.sqrt(n))/N),
    "maximum_relative_vector_error":float(np.sqrt(err2.max())/N),
    "agreement_count":int(agree.sum()),
    "agreement_Wilson_95":wilson(int(agree.sum()),n),
    "tail_count":int(tail.sum()),
    "tail_Wilson_95":wilson(int(tail.sum()),n)
}
print(json.dumps(metrics,indent=2))
with open("/work/validation_metrics.json","w") as f:
    json.dump(metrics,f,indent=2)
P=np.load("/work/answer.npz")
assert set(P.files)=={"V","d","C","e"}
for key,shape in {"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}.items():
    x=P[key]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
lo=W["box_lo"]; hi=W["box_hi"]
T=P["V"][84:]
carrier_lo=np.maximum(T,0)@lo+np.minimum(T,0)@hi+P["d"][84:]
print("affine-carrier lower bounds:",carrier_lo)
assert carrier_lo.min()>.999999999
h=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert h=="9944aa6428def5e185e58fcbefab2f1405e57ad167f4b0b83c799471b19a6ce2"
print("Candidate unchanged; all local schema and box checks passed.")
