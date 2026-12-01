# WHY: validation_summary — aggregate EXECUTE measurements and calculate the stated confidence bounds.
import numpy as np, json, hashlib
from pathlib import Path
N=2.777888055906951
src=[]; dst=[]
for p in range(1,51):
    z=np.load(f"/work/pass_{p}.npz")
    src.append(z["source__outputs"])
    dst.append(z["answer__outputs"])
src=np.concatenate(src); dst=np.concatenate(dst)
sq=np.mean((dst-src)**2,axis=1)
err=np.sqrt(sq)/N
n=len(err)
agree=int(np.count_nonzero(src.argmax(axis=1)==dst.argmax(axis=1)))
tail=int(np.count_nonzero(err>.1))
def wilson(k,n):
    z=1.96
    p=k/n
    denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [float(center-radius),float(center+radius)]
report={
    "execute_passes":[1,50],
    "calibration_vectors":n,
    "normalization_N":N,
    "relative_RMS":float(np.sqrt(sq.mean())/N),
    "relative_RMS_95_upper":float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
    "class_agreements":agree,
    "class_agreement_Wilson_95":wilson(agree,n),
    "tail_events":tail,
    "tail_Wilson_95":wilson(tail,n),
    "max_relative_vector_error":float(err.max()),
    "relative_error_quantiles":dict(zip(["median","p90","p95","p99"],map(float,np.quantile(err,[.5,.9,.95,.99])))),
    "answer_sha256":hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
}
report["calibration_bounds_meet_thresholds"]=bool(
    report["relative_RMS_95_upper"]<=.02
    and report["class_agreement_Wilson_95"][0]>=.98
    and report["tail_Wilson_95"][1]<=.01)
Path("/work/validation_summary.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
F=np.load("/work/answer.npz")
print("schema:",[(k,F[k].shape,str(F[k].dtype)) for k in F.files])
print("all weights finite:",all(np.isfinite(F[k]).all() for k in F.files))
print("max weight magnitude:",max(float(np.max(np.abs(F[k]))) for k in F.files))
