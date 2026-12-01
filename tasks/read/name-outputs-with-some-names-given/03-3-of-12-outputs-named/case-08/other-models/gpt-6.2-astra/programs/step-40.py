# WHY: Read controlled color/shape/groom effects and inspect head norms, not fit a classifier to the probes.
import numpy as np,json
meta=json.load(open('/work/detail.json'))
np.set_printoptions(precision=2,suppress=True)
def ld(passes):return np.concatenate([np.load('/work/pass_%d.npz'%i)['source__outputs'] for i in passes])
rows=sum([meta[str(i)] for i in range(4)],[])
y=ld(range(19,23))
for row in rows:
 row['brightness']=round(row['c'][1]*255)
 row['cool']=row['c'][2]>row['c'][0]
for key in ['brightness','cool','iris','roundness','scale']:
 for v in dict.fromkeys(r[key] for r in rows):
  q=y[[r[key]==v for r in rows]].mean(0)
  print(key,v,q[[9,11]],'9-11',round(q[9]-q[11],3))
rows=sum([meta[str(i)] for i in range(8,13)],[])[:72]
y=ld(range(23,28))[:72]
for c in ['red','cream','charcoal']:
 for groom in ['sleek','ruff','fall']:
  for mask in ['none','pale']:
   q=y[[r['c']==c and r['groom']==groom and r['mask']==mask for r in rows]].mean(0)
   print(c,groom,mask,'u1,2,7',q[[1,2,7]])
f=W['fc2_w']
print('row norms,centered',np.linalg.norm(f-f.mean(0),axis=1))
print('row norms times fc1',np.linalg.norm((f-f.mean(0))@W['fc1_w'],axis=1))
print('row means',f.mean(1))
