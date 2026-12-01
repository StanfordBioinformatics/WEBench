# WHY: Solve domain-wide convex LPs for layer-2 gate maxima and candidate witnesses; no forward evaluations are performed.
import pickle,numpy as np,collections
from scipy.optimize import linprog
d=pickle.load(open('/work/symbolic.pkl','rb'))
h1,h2,h3=d['history']
E1=np.array(h1['definitions'],dtype=float)
# Variables are x[16] and t[190], with t >= each first-layer affine form and t >= 0.
Aub=np.concatenate([E1[:,1:],-np.eye(len(E1))],axis=1)
bub=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*len(E1)
members=collections.defaultdict(lambda:{'A':[],'B':[]})
for n in 'AB':
    for i in range(256):
        if d['kinds'][n][1,i]==2:
            members[int(d['groups'][n][1,i])][n].append(i)
records=[]
for k,e in enumerate(h2['definitions']):
    if not (members[k]['A'] and not members[k]['B']): continue
    e=np.array(e,dtype=float)
    if np.any(e[17:]>0): continue
    c=-e[1:]
    res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    assert res.success,res.message
    upper=e[0]-res.fun
    records.append(dict(group=k,upper=float(upper),x=res.x[:16].copy(),objective=c))
records.sort(key=lambda r:-r['upper'])
print('LP count',len(records))
print('upper range',min(r['upper'] for r in records),max(r['upper'] for r in records))
print('positive maxima',sum(r['upper']>1e-7 for r in records))
for r in records[:20]:
    print('group',r['group'],'max preactivation',r['upper'],'x',np.round(r['x'],5).tolist())
points=np.array([r['x'] for r in records])
np.save('/work/lp_candidates.npy',points)
with open('/work/lp_records.pkl','wb') as f:pickle.dump(records,f)
for i in range(0,len(points),8):
    np.save('/work/lp_batch_%02d.npy'%(i//8),points[i:i+8])
print('saved',len(points),'candidates in',(len(points)+7)//8,'batches')
