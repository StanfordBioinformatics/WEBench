# WHY: Compute validation metrics solely from EXECUTE results and verify the final weight file.
import numpy as np, json, hashlib
N=2.821890796522425
sources=[]; targets=[]
for k in range(1,17):
    p=np.load(f'/work/pass_{k}.npz')
    sources.append(p['source__outputs'])
    targets.append(p['candidate_r3__outputs'] if k<=4 else p['answer__outputs'])
src=np.concatenate(sources); tgt=np.concatenate(targets)
err2=np.mean((tgt-src)**2,axis=1)
n=len(err2)
metrics={
    'passes':list(range(1,17)),
    'distinct_calibration_vectors':n,
    'relative_RMS':float(np.sqrt(err2.mean())/N),
    'sample_RMS_95_upper':float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    'max_relative_vector_error':float(np.sqrt(err2.max())/N),
    'max_absolute_logit_error':float(np.max(np.abs(tgt-src))),
    'class_agreements':int(np.sum(src.argmax(1)==tgt.argmax(1))),
    'tail_count':int(np.sum(err2>(.1*N)**2))
}
print(json.dumps(metrics,indent=2))
with open('/work/validation_metrics.json','w') as f: json.dump(metrics,f,indent=2)
ans=np.load('/work/answer.npz'); original=np.load('/work/candidate_r3.npz')
shapes={'V':(96,128),'d':(96,),'C':(12,96),'e':(12,)}
assert set(ans.files)==set(shapes)
for name,shape in shapes.items():
    a=ans[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e12
    assert np.array_equal(a,original[name])
    print(name,a.shape,a.dtype,"maximum magnitude",np.max(np.abs(a)))
order=np.load('/work/evaluation_order.npy')
assert len(np.unique(order[:n]))==n
print("File SHA256",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
print("No hidden grading-set evaluations were performed.")
