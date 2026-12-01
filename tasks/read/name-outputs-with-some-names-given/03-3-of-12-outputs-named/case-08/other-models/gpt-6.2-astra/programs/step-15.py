# WHY: Summarize measured sensitivities to color, fur pattern, eye color and head roundness.
import json, numpy as np
meta=json.load(open('/work/panel.json'))
pids=[0,1,2,3,8,9,10,11]
def load(i): return np.load('/work/pass_%d.npz'%i)['source__outputs']
np.set_printoptions(precision=2,suppress=True,linewidth=140)
for start,end in [(0,4),(4,8)]:
 Y=np.concatenate([load(k+1) for k in range(start,end)])
 rows=[q for k in range(start,end) for q in meta[str(pids[k])]]
 def show(y,rs,key,idx):
  for val in dict.fromkeys(q[key] for q in rs):
   m=y[[q[key]==val for q in rs]].mean(0)
   print(key,val,m[idx], '9-11',round(float(m[9]-m[11]),3))
 idx=[1,2,6,7,8,9,10,11]
 if start==0:
  ii=np.array([q['pattern']=='solid' for q in rows])
  show(Y[ii],[q for i,q in enumerate(rows) if ii[i]],'c',idx)
 else:
  show(Y,rows,'pattern',idx)
  ii=np.array([q['pattern']=='solid' for q in rows])
  for k in ['iris','roundness','c']:
   show(Y[ii],[q for i,q in enumerate(rows) if ii[i]],k,idx)
