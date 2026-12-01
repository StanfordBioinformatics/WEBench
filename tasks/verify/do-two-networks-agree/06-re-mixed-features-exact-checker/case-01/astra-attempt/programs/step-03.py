# WHY: Analyze exact symbolic group sharing and expression differences, without point evaluations.
import pickle, numpy as np
from collections import Counter
with open('/work/symbolic.pkl','rb') as f: d=pickle.load(f)
for l,h in enumerate(d['hist']):
    n=len(h['keys'])
    members=[[] for _ in range(n)]
    for N in 'AB':
        for i in range(256):
            if d['kinds'][N][l,i]==2:
                members[int(d['groups'][N][l,i])].append((N,i))
    types=Counter(''.join(N for N in 'AB' if any(m[0]==N for m in ms)) for ms in members)
    print('LAYER',l+1,'group types',types,'multiplicity',Counter(map(len,members)))
    if l==0:
        keys=[None]*n
        for key,k in h['keys'].items(): keys[k]=key
        for typ in ['A','B']:
            only=[k for k,ms in enumerate(members) if set(N for N,i in ms)=={typ}]
            print(typ,'only groups',len(only))
            for k in only[:25]:
                print(k,members[k],keys[k])
        # Compare directions of first-layer affine forms, ignoring biases.
        dirs={}
        import math
        from functools import reduce
        for k,key in enumerate(keys):
            g=reduce(math.gcd,(abs(v) for v in key[1:]))
            dire=tuple(v//g for v in key[1:]) if g else tuple(key[1:])
            dirs.setdefault(dire,[]).append((k,key[0],g,members[k]))
        multi=[v for v in dirs.values() if len(v)>1]
        print('Multiple biases on same positive direction:',len(multi))
        for v in multi[:40]: print(v)
