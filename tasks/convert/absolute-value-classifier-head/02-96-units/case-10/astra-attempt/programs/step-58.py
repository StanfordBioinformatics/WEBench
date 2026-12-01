# WHY: Summarize actual EXECUTE measurements and verify weights/domain bounds without evaluating a network.
import numpy as np, json, hashlib
N=2.4444730404703066
S=[]; Y=[]; used=[]
for p in range(1,51):
    r=np.load(f"/work/pass_{p}.npz")
    key="retain_pair__outputs" if p<=4 else "answer__outputs"
    if key not in r.files:
        continue
    S.append(r["source__outputs"]); Y.append(r[key]); used.append(p)
S=np.concatenate(S); Y=np.concatenate(Y)
e2=np.mean((Y-S)**2,axis=1); n=len(e2)
agree=Y.argmax(axis=1)==S.argmax(axis=1)
tail=np.sqrt(e2)/N>.1
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    center=(ph+z*z/(2*n))/den
    rad=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [float(max(0,center-rad)),float(min(1,center+rad))]
summary={
    "n_calibration_vectors":n,
    "raw_rms":float(np.sqrt(e2.mean())),
    "relative_rms":float(np.sqrt(e2.mean())/N),
    "relative_rms_95_upper":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
    "relative_max":float(np.sqrt(e2.max())/N),
    "class_disagreements":int((~agree).sum()),
    "agreement_Wilson95":wilson(int(agree.sum()),n),
    "tail_count":int(tail.sum()),
    "tail_Wilson95":wilson(int(tail.sum()),n),
    "measured_passes":used
}
print(json.dumps(summary,indent=2))
ans=np.load("/work/answer.npz"); original=np.load("/work/retain_pair.npz")
schema={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(ans.files)==set(schema)
for k,shape in schema.items():
    assert ans[k].shape==shape and ans[k].dtype==np.float64
    assert np.isfinite(ans[k]).all() and np.abs(ans[k]).max()<=1e12
    assert np.array_equal(ans[k],original[k])
    print(k,ans[k].shape,str(ans[k].dtype),"maxabs",float(np.abs(ans[k]).max()))
src=np.load("/work/source_arrays.npz")
L=ans["V"][84:]
bounds=np.maximum(L,0)@src["box_lo"]+np.minimum(L,0)@src["box_hi"]+ans["d"][84:]
print("Affine-carrier minimum box bounds:",bounds.tolist())
print("Unchanged answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
order=np.load("/work/test_order.npy")
indices=np.r_[order[:16],order[40:400]]
assert len(indices)==n and len(np.unique(indices))==n
summary["tested_calibration_indices"]=indices.tolist()
with open("/work/final_measurements.json","w") as f:
    json.dump(summary,f,indent=2)
