# WHY: Compute validation statistics from EXECUTE results and verify weight/domain invariants only.
import numpy as np, json, hashlib
N=2.777888055906951
sources,predictions=[],[]
for p in range(2,31):
    r=np.load(f"/work/pass_{p}.npz")
    sources.append(r["source__outputs"])
    key="candidate_A_oriented__outputs" if p<10 else "answer__outputs"
    predictions.append(r[key])
source=np.concatenate(sources)
pred=np.concatenate(predictions)
assert len(source)==200
err2=np.mean((pred-source)**2,axis=1)
relative_error=np.sqrt(err2)/N
agree=source.argmax(1)==pred.argmax(1)
tail=relative_error>.1
def wilson(k,n):
    z=1.96
    phat=k/n
    den=1+z*z/n
    mid=(phat+z*z/(2*n))/den
    half=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]
stats={
    "execute_passes":[2,30],
    "distinct_vectors":len(source),
    "relative_RMS":float(np.sqrt(err2.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(err2)))/N),
    "maximum_relative_vector_error":float(relative_error.max()),
    "class_agreements":int(agree.sum()),
    "agreement_Wilson_95":wilson(int(agree.sum()),len(agree)),
    "tail_events":int(tail.sum()),
    "tail_Wilson_95":wilson(int(tail.sum()),len(tail))
}
print(json.dumps(stats,indent=2))
a=np.load("/work/answer.npz")
original=np.load("/work/candidate_A_oriented.npz")
assert set(a.files)=={"V","d","C","e"}
for k,shape in {"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.all(np.isfinite(a[k])) and np.max(np.abs(a[k]))<=1e12
    assert np.array_equal(a[k],original[k])
print("largest absolute weight:",max(float(np.max(np.abs(a[k]))) for k in a.files))
V,d=a["V"][84:],a["d"][84:]
lb=np.maximum(V,0)@W["box_lo"]+np.minimum(V,0)@W["box_hi"]+d
print("affine-carrier lower bounds over entire box:",lb)
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
open("/work/final_validation_summary.json","w").write(json.dumps(stats,indent=2))
