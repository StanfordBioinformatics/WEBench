# WHY: Final validation summary using EXECUTE results only, plus artifact integrity and parameter checks.
import numpy as np, json, hashlib
N=2.722005621256529
parts=[np.load(f"/work/pass_{k}.npz") for k in range(1,51)]
source=np.concatenate([p["source__outputs"] for p in parts])
pred=np.concatenate([p["keep_cancel__outputs"] for p in parts])
sq=np.mean((pred-source)**2,axis=1)
n=len(sq)
correct=int(np.sum(np.argmax(pred,axis=1)==np.argmax(source,axis=1)))
tails=int(np.sum(np.sqrt(sq)/N>.1))
def wilson(k,n):
    z=1.96; p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]
summary={
    "EXECUTE_passes": [1,50],
    "distinct_calibration_vectors": n,
    "relative_RMS": float(np.sqrt(sq.mean())/N),
    "relative_RMS_95_upper": float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
    "class_agreements": correct,
    "class_agreement_Wilson_95": wilson(correct,n),
    "tail_events": tails,
    "tail_Wilson_95": wilson(tails,n),
    "maximum_relative_error": float(np.sqrt(sq.max())/N),
}
assert n==384
assert len(np.unique(np.load("/work/evaluation_order.npy")[:384]))==384
a=open("/work/answer.npz","rb").read()
k=open("/work/keep_cancel.npz","rb").read()
assert a==k
summary["answer_SHA256"]=hashlib.sha256(a).hexdigest()
with open("/work/validation_summary.json","w") as f:
    json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
P=np.load("/work/answer.npz")
assert set(P.files)=={"V","d","C","e"}
for name,shape in [("V",(96,128)),("d",(96,)),("C",(12,96)),("e",(12,))]:
    x=P[name]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    print(name, x.shape, x.dtype, "max_abs", np.max(np.abs(x)))
