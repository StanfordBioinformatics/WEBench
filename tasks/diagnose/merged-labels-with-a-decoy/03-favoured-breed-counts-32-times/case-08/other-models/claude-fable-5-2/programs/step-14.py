# WHY: evolution step 2 for the AmBulldog-typicality search (archive pass 6, select by J, write generation 2).
import numpy as np, json, sys
sys.path.insert(0,'/work')
import render as R, gen as G
GEN=1; PASS=6
names = ['AmBulldog','PitBull','Bombay','Boxer','BritShort','GreatPyr','Havanese','RussBlue','Samoyed','Sphynx','Staffy','Wheaten']
st=json.load(open('/work/es_state.json')); assert st['gen']==GEN
Z=np.load('/work/pass_%d.npz'%PASS)['source__outputs']
others=[1,3,2,4,9,5,6,8]
for p,z in zip(st['pop'],Z):
    st['archive'].append({'p':p,'z':[float(v) for v in z],'J':float(z[0]-max(z[j] for j in others)),'gen':GEN})
arc=sorted(st['archive'],key=lambda a:-a['J'])
print('archive size',len(arc))
for a in arc[:8]:
    z=np.array(a['z']); print('gen %d J=%.2f  AmB=%.2f Staffy=%.2f Wheaten=%.2f RussBlue=%.2f  Staffy-AmB=%.2f  top=%s'%(a['gen'],a['J'],z[0],z[10],z[11],z[7],z[10]-z[0],names[int(z.argmax())]))
print('best params:', json.dumps(arc[0]['p']))
rng=np.random.default_rng(1000+GEN)
parents=[a['p'] for a in arc[:4]]
pop=[]
for i,par in enumerate(parents):
    n = 6 if i==0 else (4 if i==1 else 3)
    for k in range(n): pop.append(G.mutate(par,rng,1.0 if k%3<2 else 1.8))
pop=pop[:16]
X=np.stack([R.to_x(G.render(p)) for p in pop]).astype(np.float64)
assert np.isfinite(X).all() and np.abs(X).max()<=2.0001
np.save('/work/es_gen%d.npy'%(GEN+1),X)
st['gen']=GEN+1; st['pop']=pop
json.dump(st,open('/work/es_state.json','w'))
print('saved generation',GEN+1)
