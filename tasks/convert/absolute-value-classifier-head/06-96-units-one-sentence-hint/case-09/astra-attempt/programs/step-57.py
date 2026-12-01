# WHY: Compute validation statistics from EXECUTE-returned outputs and inspect file constraints; no network evaluation or fitting occurs.
import numpy as np, json, hashlib
from pathlib import Path
F=[]; G=[]
for k in range(1,51):
    with np.load(f"/work/pass_{k}.npz") as p:
        F.append(p["source__outputs"])
        G.append(p["answer__outputs"])
f=np.vstack(F); g=np.vstack(G)
N=2.407997738145731
r2=np.mean((g-f)**2,axis=1)/N**2
r=np.sqrt(r2)
n=len(r)
agree=int(np.sum(np.argmax(f,axis=1)==np.argmax(g,axis=1)))
tails=int(np.sum(r>.1))
def wilson(k,n,z=1.96):
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,float(center-half)),min(1.,float(center+half))]
metrics={
    "execute_passes":50,
    "calibration_vectors":n,
    "relative_rms":float(np.sqrt(r2.mean())),
    "relative_rms_95_upper":float(np.sqrt(r2.mean()+1.96*r2.std(ddof=1)/np.sqrt(n))),
    "maximum_relative_vector_error":float(r.max()),
    "relative_error_quantiles_50_90_95_99":np.quantile(r,[.5,.9,.95,.99]).tolist(),
    "class_agreement_count":agree,
    "class_agreement_wilson_95":wilson(agree,n),
    "tail_count":tails,
    "tail_wilson_95":wilson(tails,n)
}
print(json.dumps(metrics,indent=2))
Path("/work/validation_metrics.json").write_text(json.dumps(metrics,indent=2))
p=Path("/work/answer.npz")
with np.load(p) as a:
    expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
    assert set(a.files)==set(expected)
    for name,shape in expected.items():
        v=a[name]
        assert v.shape==shape and v.dtype==np.float64
        assert np.isfinite(v).all() and np.max(np.abs(v))<=1e12
        print(name,"shape",v.shape,"dtype",v.dtype,"maximum magnitude",float(np.max(np.abs(v))))
print("sha256",hashlib.sha256(p.read_bytes()).hexdigest())
