# WHY: Summarize saved EXECUTE outputs and verify submission tensors; no network evaluation or fitting.
import numpy as np, json, hashlib
from pathlib import Path
N=2.46139150146327
def wilson(k,n):
    z=1.96; p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-rad),float(mid+rad)]
def summarize(src,tgt):
    err2=np.mean((tgt-src)**2,axis=1)
    n=len(err2); agree=int(np.sum(src.argmax(1)==tgt.argmax(1)))
    tail=int(np.sum(np.sqrt(err2)/N>.1))
    return dict(n=n,relative_rms=float(np.sqrt(err2.mean())/N),
                relative_rms_95_upper=float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
                max_relative_error=float(np.sqrt(err2.max())/N),
                class_agreements=agree,agreement_wilson95=wilson(agree,n),
                tail_count=tail,tail_wilson95=wilson(tail,n))
src=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(16,40)])
tgt=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in range(16,40)])
comp=np.load('/work/comparison_results.npz')
report={
    'validation_passes_16_to_39':summarize(src,tgt),
    'all_240_distinct_vectors':summarize(np.vstack([comp['source'],src]),np.vstack([comp['C'],tgt]))
}
for key,value in report.items():
    print(key,json.dumps(value,indent=2))
ans=np.load('/work/answer.npz')
expected={'V':(92,128),'d':(92,),'C':(12,92),'e':(12,)}
assert set(ans.files)==set(expected)
for k,shape in expected.items():
    assert ans[k].shape==shape and ans[k].dtype==np.float64
    assert np.isfinite(ans[k]).all() and np.max(np.abs(ans[k]))<=1e12
assert Path('/work/answer.npz').read_bytes()==Path('/work/candidate_C.npz').read_bytes()
print("Unchanged candidate C; SHA256:",hashlib.sha256(Path('/work/answer.npz').read_bytes()).hexdigest())
Path('/work/final_measurements.json').write_text(json.dumps(report,indent=2))
