# WHY: Maximize concave layer-2 pre-activations by LP over the full box.
# Candidate points come only from weights and domain constraints, not observed behavior.
import pickle, numpy as np
from scipy.optimize import linprog
from collections import Counter
with open('/work/symbolic.pkl','rb') as f: d=pickle.load(f)
allkeys=[]
membersall=[]
for l,h in enumerate(d['hist']):
    keys=[None]*len(h['keys'])
    for key,k in h['keys'].items(): keys[k]=key
    allkeys.append(keys)
    ms=[[] for _ in keys]
    for N in 'AB':
        for i in range(256):
            if d['kinds'][N][l,i]==2:
                ms[int(d['groups'][N][l,i])].append((N,i))
    membersall.append(ms)
K1=np.array(allkeys[0],dtype=float)
# t >= each first-layer affine form, t >= 0. Positive weighted sums have exact minima.
Aub=np.concatenate([K1[:,1:],-np.eye(len(K1))],axis=1)
bub=-K1[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(u)) for u in d['hist'][0]['newuppers']]
candidates=[]
for k,key in enumerate(allkeys[1]):
    if not any(N=='A' for N,i in membersall[1][k]): continue
    if not all(v<=0 for v in key[17:]): continue
    if not any(v<0 for v in key[17:]): continue
    norm=max(abs(v) for v in key[17:])
    c=-np.array(key[1:],dtype=float)/norm
    res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    assert res.success,res.message
    maximum=key[0]/norm-res.fun
    candidates.append(dict(group=k,point=res.x[:16].copy(),maximum=maximum,
                           norm=norm,shared=any(N=='B' for N,i in membersall[1][k])))
print('Caps maximized',len(candidates),'shared',sum(v['shared'] for v in candidates))
print('Maximum normalized cap quantiles',np.quantile([v['maximum'] for v in candidates],
                                                    [0,.1,.25,.5,.75,.9,1]))
# Derive a worst-case downstream sensitivity for each A layer-2 group from coefficients.
q=d['yq']['A']
Y=np.array([float(c)/(2**q) for c in d['Y']['A'][0]])
offset2=d['hist'][1]['d']
offset3=d['hist'][2]['d']
K3=np.array(allkeys[2],dtype=float)
L=np.abs(Y[offset2:offset3]) + np.abs(Y[offset3:]) @ np.abs(K3[:,offset2:offset3])
for v in candidates:
    v['score']=max(0.,v['maximum'])*v['norm']*L[v['group']]
candidates.sort(key=lambda v:(not v['shared'],v['score']),reverse=True)
pts=np.array([v['point'] for v in candidates])
np.save('/work/cap_candidates.npy',pts)
with open('/work/cap_candidates.pkl','wb') as f: pickle.dump(candidates,f)
print('Unique LP points to 10 decimals',len(set(tuple(np.round(p,10)) for p in pts)))
for j,v in enumerate(candidates[:16]):
    print(j,'group',v['group'],'max',v['maximum'],'score',v['score'],'shared',v['shared'])
np.save('/work/cap_batch0.npy',pts[:8])
