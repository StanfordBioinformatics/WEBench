# WHY: Analyze unmatched affine expressions and their exact coefficient differences, not network behavior.
import pickle, numpy as np, math, collections
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
for layer in (2,3):
    h=d['history'][layer-1]
    members=collections.defaultdict(lambda:{'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][layer-1,i]==2:
                members[int(d['groups'][n][layer-1,i])][n].append(i)
    print('\nLAYER',layer)
    dirs=collections.defaultdict(list)
    for k,e in enumerate(h['definitions']):
        g=math.gcd(*e[1:])
        if g: dirs[tuple(v//g for v in e[1:])].append((k,Fraction(e[0],g),members[k]))
    unequal=[m for m in dirs.values() if len(m)>1]
    print('nonconstant proportional, distinct bias:',len(unequal))
    for m in unequal[:20]: print(m)
    ak=[k for k,m in members.items() if m['A'] and not m['B']]
    bk=[k for k,m in members.items() if m['B'] and not m['A']]
    A=np.array([h['definitions'][k] for k in ak],float)
    B=np.array([h['definitions'][k] for k in bk],float)
    An=A/np.linalg.norm(A,axis=1)[:,None]
    Bn=B/np.linalg.norm(B,axis=1)[:,None]
    cos=An@Bn.T
    pairs=np.argmax(cos,axis=1)
    print('nearest cosine min/median/max:',np.min(np.max(cos,axis=1)),np.median(np.max(cos,axis=1)),np.max(cos))
    for ia in np.argsort(-np.max(cos,axis=1))[:12]:
        ka,kb=ak[ia],bk[pairs[ia]]
        ea,eb=h['definitions'][ka],h['definitions'][kb]
        pivot=int(np.argmax(np.abs(np.array(ea,float)[1:]))+1)
        ratio=Fraction(ea[pivot],eb[pivot]) if eb[pivot] else Fraction(1)
        diffs=[(d['variables'][j],Fraction(a)-ratio*b) for j,(a,b) in enumerate(zip(ea,eb)) if Fraction(a)-ratio*b]
        print('pair',ka,kb,'units',members[ka],members[kb],
              'cos',cos[ia,pairs[ia]],'ratio',ratio,'diff',diffs[:22],'nterms',len(diffs))
    print('support sizes',collections.Counter(sum(c!=0 for c in e) for e in h['definitions']))
