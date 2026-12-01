# WHY: Compare already-built candidates using EXECUTE logits; this block does not evaluate a network or fit weights.
import numpy as np, json
from scipy.special import softmax
m=json.load(open('/work/candidate_manifest.json'))
p1=np.load('/work/pass_1.npz')
print("pass 1 keys",p1.files)
teacher=np.asarray(p1['source__outputs'])[:8]
pt=softmax(teacher,axis=1)
scores=[]
for p in range(2,18):
    d=np.load(f'/work/pass_{p}.npz')
    for key in d.files:
        if not key.endswith('__outputs'): continue
        k=int(key[1:3])
        y=np.asarray(d[key])
        pc=softmax(y,axis=1)
        tv=np.abs(pc-pt).sum(1)/2
        score=dict(id=k,tv=float(tv.mean()),
                   agreement=float(np.mean(y.argmax(1)==teacher.argmax(1))),
                   centered_logit_rmse=float(np.sqrt(np.mean(((y-y.mean(1,keepdims=True))-
                                                (teacher-teacher.mean(1,keepdims=True)))**2))))
        scores.append(score)
scores.sort(key=lambda d:d['tv'])
for s in scores:
    z=m[s['id']]
    print(s['id'],z['metric'],z['lam'],
          "TV",round(s['tv'],6),"agreement",s['agreement'],
          "logit RMSE",round(s['centered_logit_rmse'],4))
shortlist=[s['id'] for s in scores[:8]]
json.dump(dict(pilot=scores,shortlist=shortlist),open('/work/comparison.json','w'),indent=2)
print("Eight-candidate shortlist:",shortlist)
print("Next shared comparison indices:",[0,1,2,3,4,6,7,8,9,10,11,12,13,14,15,16])
