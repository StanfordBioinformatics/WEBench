# WHY: Summarize matched side-profile interventions and compare weight contrasts within the inferred families.
import numpy as np,json
m=json.load(open('/work/body.json'))
np.set_printoptions(precision=2,suppress=True,linewidth=130)
def panel(ids,passes):
 return sum([m[str(i)] for i in ids],[]),np.concatenate([np.load('/work/pass_%d.npz'%p)['source__outputs'] for p in passes])
r,y=panel(range(4),range(28,32))
for c in ['red','charcoal']:
 for pt in ['solid','ventral','dorsal','mixed']:
  print(c,pt,'1,2,7',y[[q['c']==c and q['pattern']==pt for q in r]].mean(0)[[1,2,7]])
r,y=panel(range(4,7),range(32,35))
for c in ['red','sand']:
 for gm in ['sleek','ruff','fall']:
  print(c,gm,'1,2,7',y[[q['c']==c and q['groom']==gm for q in r]].mean(0)[[1,2,7]])
r,y=panel([10,11],[35,36])
for k in ['c','compact','scale']:
 for v in dict.fromkeys(z[k] for z in r):
  a=y[[q[k]==v for q in r]].mean(0);print(k,v,'9,11',a[[9,11]],round(a[9]-a[11],3))
def norm(t):return t/np.linalg.norm(t,axis=1,keepdims=True)
pairs=[(9,11),(1,7),(2,7),(1,2),(3,4),(0,4),(3,0),(6,8),(5,8),(6,5),(10,11)]
print("pairs",pairs)
for a in [W['fc2_w'],W['fc2_w']@W['fc1_w']]:
 d=norm(np.stack([a[i]-a[j] for i,j in pairs]))
 print("contrast cosines, first four rows")
 print((d@d.T)[:4])
