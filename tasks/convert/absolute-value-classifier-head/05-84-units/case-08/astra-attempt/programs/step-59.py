# WHY: Summarize saved EXECUTE outputs and verify weight/schema properties and affine-unit box bounds.
import numpy as np, json, hashlib
from pathlib import Path
source=[]; target=[]
for p in range(1,51):
    z=np.load(f"/work/pass_{p}.npz")
    source.append(z["source__outputs"])
    target.append(z["rank11__outputs"] if p<=8 else z["answer__outputs"])
source=np.concatenate(source); target=np.concatenate(target)
N=3.0045987948590565; n=len(source)
err2=np.mean((source-target)**2,axis=1); err=np.sqrt(err2)
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    mid=(ph+z*z/(2*n))/den
    half=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]
match=int(np.sum(np.argmax(source,axis=1)==np.argmax(target,axis=1)))
tail=int(np.sum(err/N>.1))
answer=np.load("/work/answer.npz"); s=np.load("/work/source_arrays.npz")
assert set(answer.files)=={"V","d","C","e"}
for k,shape in {"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}.items():
    assert answer[k].shape==shape
    assert answer[k].dtype==np.float64
    assert np.isfinite(answer[k]).all()
    assert np.abs(answer[k]).max()<=1e12
v,d=answer["V"][-11:],answer["d"][-11:]
lower=np.maximum(v,0)@s["box_lo"]+np.minimum(v,0)@s["box_hi"]+d
report=dict(
    execute_passes="1-50",distinct_calibration_vectors=n,
    relative_rms=float(np.sqrt(np.mean(err2))/N),
    relative_rms_upper_95_at_validation_n=float(np.sqrt(np.mean(err2)+1.96*np.std(err2,ddof=1)/np.sqrt(n))/N),
    agreements=match,agreement_fraction=match/n,agreement_wilson=wilson(match,n),
    errors_above_0_1N=tail,tail_wilson=wilson(tail,n),
    max_relative_error=float(err.max()/N),
    error_quantiles=np.quantile(err,[.5,.9,.95,.99,1]).tolist(),
    min_affine_unit_box_lower_bound=float(lower.min()),
    largest_weight_magnitude=float(max(np.abs(answer[k]).max() for k in answer.files)),
    unchanged_from_weight_only_default=Path("/work/answer.npz").read_bytes()==Path("/work/rank11.npz").read_bytes(),
    answer_sha256=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
print(json.dumps(report,indent=2))
Path("/work/final_validation.json").write_text(json.dumps(report,indent=2))
np.savez("/work/final_validation_outputs.npz",source=source,target=target)
