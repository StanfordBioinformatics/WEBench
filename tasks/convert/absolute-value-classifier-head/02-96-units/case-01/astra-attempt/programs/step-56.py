# WHY: Summarize saved EXECUTE results and verify submitted weights; no network evaluation or fitting.
import numpy as np, json, hashlib
N=2.722005621256529
source=[]; target=[]
for p in range(1,51):
    R=np.load(f"/work/pass_{p}.npz")
    source.append(R["source__outputs"])
    target.append(R["retain_cancel__outputs"] if p==1 else R["answer__outputs"])
source=np.concatenate(source); target=np.concatenate(target)
err2=np.mean((target-source)**2,axis=1)
n=len(err2)
agreement=source.argmax(axis=1)==target.argmax(axis=1)
tail=np.sqrt(err2)/N>0.1
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]
audit={
    "execute_passes":[1,50],"calibration_vectors":n,
    "relative_rms":float(np.sqrt(err2.mean())/N),
    "relative_rms_95_upper":float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    "max_relative_error":float(np.sqrt(err2.max())/N),
    "class_agreements":int(agreement.sum()),
    "agreement_wilson_95":wilson(agreement.sum(),n),
    "tail_count":int(tail.sum()),
    "tail_wilson_95":wilson(tail.sum(),n),
}
print(json.dumps(audit,indent=2))
Z=np.load("/work/source_arrays.npz"); P=np.load("/work/answer.npz")
assert set(P.files)=={"V","d","C","e"}
shapes={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
for key,shape in shapes.items():
    a=P[key]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e12
    print(key,a.shape,a.dtype,"max magnitude",float(np.max(np.abs(a))))
L=P["V"][84:]; shift=P["d"][84:]
bound=np.maximum(L,0)@Z["box_lo"]+np.minimum(L,0)@Z["box_hi"]+shift
print("12 affine-carrier box lower bounds:",bound)
assert np.all(bound>0)
assert np.array_equal(P["C"][:,84:],np.eye(12))
assert open("/work/answer.npz","rb").read()==open("/work/retain_cancel.npz","rb").read()
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/audit.json","w") as f:
    json.dump(audit,f,indent=2)
