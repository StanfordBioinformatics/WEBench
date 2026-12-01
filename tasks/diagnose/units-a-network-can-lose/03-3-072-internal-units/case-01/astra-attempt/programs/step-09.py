# WHY: Apply symbolic activation-region certificates to rule out non-silent single and paired removals.
import numpy as np, pickle, sys, time
sys.path.insert(0,'/work')
import region_certify as rc
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
Ai,Vi,bi=rc.initialize(W,s)
state=dict(pairs=np.ones((1536,1536),dtype=bool),
           singles=np.ones(1536,dtype=bool),
           remaining2=set(range(1536))-{316,326,365,975,1186},
           cells=[],evidence=[])
start=time.time()
for number in range(2):
    force=None
    if number:
        i=int(np.flatnonzero(state['singles'])[0])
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
    print('cell',number,'margin',cell['margin'],'active first',int(active.sum()),
          'L2 excluded',len(eliminated),'L2 remaining',len(state['remaining2']),
          'kink',kink,'first filter',result,'elapsed',round(time.time()-start,2),flush=True)
with open('/work/completeness.pkl','wb') as f: pickle.dump(state,f)
