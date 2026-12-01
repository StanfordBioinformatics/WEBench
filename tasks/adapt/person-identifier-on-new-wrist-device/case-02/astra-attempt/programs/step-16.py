# WHY: Summarize already-returned EXECUTE results; do not change or select weights using these results.
import numpy as np, json, hashlib
keys=['source__outputs','bias_only__outputs','answer__outputs']
y=np.asarray(W['fewshot_y']).astype(int)
report={}
for key in keys:
    out=np.concatenate([np.load(f'/work/pass_{j}.npz')[key] for j in range(1,11)],axis=0)
    pred=out.argmax(1)
    correct=(pred==y)
    report[key]={'accuracy':float(correct.mean()),
                 'correct':int(correct.sum()),'finite':bool(np.isfinite(out).all())}
    print(key,report[key])
    print("  class correct out of 5:",[int(correct[y==k].sum()) for k in range(10)])
    print("  prediction counts:",np.bincount(pred,minlength=10).tolist())
expected=json.load(open('/work/commitment.json'))['sha256']
actual=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
print('Committed file unchanged:',actual==expected)
assert actual==expected
with open('/work/diagnostic_report.json','w') as f:
    json.dump(report,f)
