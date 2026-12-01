# WHY: Extend exact kink and affine-form exclusions to additional feasible activation regions.
import numpy as np, pickle, sys, time
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
with open('/work/completeness.pkl','rb') as f: state=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
start=time.time()
for rep in range(6):
    number=len(state['cells'])
    ids=np.flatnonzero(state['singles'])
    force=None
    if len(ids):
        i=int(ids[number%len(ids)])
        force=(int(s['unit_group'][i]),int(s['unit_sign'][i]))
    cell=rc.make_cell(W,s,100+number,force)
    active,AA,F=rc.coefficients(W,s,cell,Ai,Vi,bi)
    eliminated,vals=rc.layer2_exclusions(W,cell,F,state['remaining2'])
    state['remaining2'].difference_update(eliminated)
    kink=rc.find_kink(W,cell,F,1000+number)
    result=None
    if kink:
        result=rc.kink_filter(W,AA,F,Vi,kink[0],state['pairs'],state['singles'])
    state['cells'].append(cell)
    state['evidence'].append(dict(eliminated=eliminated,maxima=vals,kink=kink,result=result))
    print('cell',number,'L2 excluded',len(eliminated),'L2 remaining',len(state['remaining2']),
          'kink',kink,'first filter',result,'elapsed',round(time.time()-start,2),flush=True)
    with open('/work/completeness.pkl','wb') as f: pickle.dump(state,f)
print('remaining L2',sorted(state['remaining2']))
print('remaining first singles',np.flatnonzero(state['singles']).tolist())
