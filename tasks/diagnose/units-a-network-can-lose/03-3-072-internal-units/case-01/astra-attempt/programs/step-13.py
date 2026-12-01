# WHY: Target the remaining first-layer possibilities using feasible regions where those units are active.
import numpy as np, pickle, sys, time
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
with open('/work/completeness.pkl','rb') as f: state=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
print('remaining first units: bounds and group size')
for i in np.flatnonzero(state['singles']):
    print(int(i),s['lb'][i],s['ub'][i],len(s['signed'][tuple(s['K'][s['unit_group'][i]].astype(int))]))
start=time.time()
for rep in range(6):
    number=len(state['cells'])
    ids=np.flatnonzero(state['singles'])
    if not len(ids): break
    i=int(ids[rep%len(ids)])
    force=(int(s['unit_group'][i]),int(s['unit_sign'][i]))
    cell=rc.make_cell(W,s,100+number,force)
    active,AA,F=rc.coefficients(W,s,cell,Ai,Vi,bi)
    assert active[i]
    kink=rc.find_kink(W,cell,F,1000+number)
    result=None
    if kink:
        result=rc.kink_filter(W,AA,F,Vi,kink[0],state['pairs'],state['singles'])
    state['cells'].append(cell)
    state['evidence'].append(dict(eliminated=[],maxima={},kink=kink,result=result))
    print('cell',number,'target',i,'kink',kink,'filter',result,
          'elapsed',round(time.time()-start,2),flush=True)
    with open('/work/completeness.pkl','wb') as f: pickle.dump(state,f)
print('remaining first singles',np.flatnonzero(state['singles']).tolist())
print('remaining first pairs count',int(np.triu(state['pairs'],1).sum()))
