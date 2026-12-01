# WHY: Inspect exact ReLU identities and affine coefficient structure to simplify a domain-wide verification problem.
import numpy as np,pickle,collections,math
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
h1,h2,h3=d['history']
lookup={tuple(e):k for k,e in enumerate(h1['definitions'])}
opposites=[]
for k,e in enumerate(h1['definitions']):
    t=tuple(-v for v in e)
    if t in lookup and k<lookup[t]: opposites.append((k,lookup[t]))
print('exact opposite pairs layer1',len(opposites),opposites[:30])
for k,e in enumerate(h1['definitions'][:15]):
    print('g1',k,'def',e,'upper',h1['ubounds'][k])
print('layer1 affine rank',np.linalg.matrix_rank(np.array(h1['definitions'],float)))
print('layer2 samples:')
for k in [0,1,2,10,28,46,197,198,218,251]:
    e=h2['definitions'][k]
    print('g2',k,'const',e[0],'x',e[1:17],'coeff frequency',collections.Counter(e[17:]),
          'upper',h2['ubounds'][k])
    print('top terms',sorted([(d['variables'][j],c) for j,c in enumerate(e) if c],key=lambda t:-abs(t[1]))[:12])
print('layer3 samples:')
for k in [0,1,147,184,367]:
    e=h3['definitions'][k]
    print('g3',k,'const',e[0],'x',e[1:17],'coeff frequency',collections.Counter(e[17:]).most_common(12))
