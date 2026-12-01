# WHY: Inspect domain-wide bounds and coefficient structure, and check available MILP solvers.
import pickle, numpy as np, importlib.util
from collections import Counter
with open('/work/symbolic.pkl','rb') as f: d=pickle.load(f)
for mod in ['scipy','highspy','gurobipy','pyscipopt','z3']:
    print(mod, bool(importlib.util.find_spec(mod)))
h=d['hist'][0]
keys=[None]*len(h['keys'])
for key,k in h['keys'].items(): keys[k]=key
ratios=[]
for k,key in enumerate(keys):
    r=sum(abs(v) for v in key[1:])
    ratios.append(key[0]/r)
print('L1 bias / input radius quantiles:',np.quantile(ratios,[0,.1,.25,.5,.75,.9,1]))
for k in np.argsort(ratios)[:15]:
    key=keys[k]
    print('L1 negative extreme',k,'bias/radius',ratios[k],'key',key)
for l in [1,2]:
    h=d['hist'][l]
    keys=[None]*len(h['keys'])
    for key,k in h['keys'].items(): keys[k]=key
    print('L',l+1,'coefficient sign counts',Counter((sum(v<0 for v in key[17:]),
                  sum(v>0 for v in key[17:])) for key in keys).most_common(10))
    for k in range(3):
        key=keys[k]
        nz=[(j,v) for j,v in enumerate(key) if v]
        print('L',l+1,'group',k,'constant',key[0],'first terms',nz[:20],
              'upper',h['newuppers'][k])
print('Output group coefficient signs and magnitudes')
for N in 'AB':
    out=np.array([float(c)/(2**d['yq'][N]) for c in d['Y'][N][0]])
    print(N, 'nonzero',np.count_nonzero(out),'range',out.min(),out.max(),
          'constant and input terms',out[:17])
