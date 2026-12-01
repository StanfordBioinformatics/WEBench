# WHY: Derive exact paired-unit difference identities and tighter LP gate bounds for a verification MILP.
import numpy as np,pickle,collections
from scipy.optimize import linear_sum_assignment
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
pairings={}
for layer in (2,3):
    h=d['history'][layer-1]
    members=collections.defaultdict(lambda:{'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][layer-1,i]==2:
                members[int(d['groups'][n][layer-1,i])][n].append(i)
    ak=[k for k,m in members.items() if m['A'] and not m['B']]
    bk=[k for k,m in members.items() if m['B'] and not m['A']]
    A=np.array([h['definitions'][k] for k in ak],float)
    B=np.array([h['definitions'][k] for k in bk],float)
    An=A/np.linalg.norm(A,axis=1)[:,None]
    Bn=B/np.linalg.norm(B,axis=1)[:,None]
    ai,bi=linear_sum_assignment(-(An@Bn.T))
    pairs=[(ak[i],bk[j]) for i,j in zip(ai,bi)]
    off=h['old_dim']
    eq=sum(d['diff'][off+a]==-d['diff'][off+b] for a,b in pairs)
    print('layer',layer,'pairs',len(pairs),'matched output coefficients',eq)
    print('ratio1 diff support distribution',collections.Counter(sum(x!=y for x,y in zip(h['definitions'][a],h['definitions'][b])) for a,b in pairs))
    if layer==2:
        print('all paired deltas have two positive unit coefficients:',
              all(sorted(x-y for x,y in zip(h['definitions'][a],h['definitions'][b]) if x!=y)==[1,1] for a,b in pairs))
    pairings[layer]=pairs
with open('/work/pairings.pkl','wb') as f:pickle.dump(pairings,f)
