# WHY: Compare exact symbolic groups and first-layer affine directions to locate structural differences; no inputs are evaluated.
import pickle, numpy as np, math, collections
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
W=dict(np.load('/work/weights_copy.npz'))
for l,h in enumerate(d['history'],1):
    members=collections.defaultdict(lambda: {'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][l-1,i]==2:
                members[int(d['groups'][n][l-1,i])][n].append(i)
    categories=collections.Counter(('shared' if m['A'] and m['B'] else 'A only' if m['A'] else 'B only') for m in members.values())
    print('layer',l,'group membership',categories,'multiplicities',collections.Counter(sum(map(len,m.values())) for m in members.values()))
    if l==1:
        for k,m in members.items():
            if not (m['A'] and m['B']):
                print('unshared',k,m,'expression',h['definitions'][k])
print('DIRECTION MATCHES')
dirs=collections.defaultdict(list)
for n in 'AB':
    for i in range(256):
        row=W[n+'_W1'][i]
        ee=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in row)
        ints=[int(Fraction(float(v))*(1<<ee)) for v in row]
        gcd=math.gcd(*ints)
        if gcd==0: continue
        key=tuple(v//gcd for v in ints)
        bias=Fraction(float(W[n+'_b1'][i]))/Fraction(gcd,1<<ee)
        dirs[key].append((n,i,bias,int(d['kinds'][n][0,i])))
for key,m in dirs.items():
    if len(set(t[2] for t in m))>1:
        print('same direction differing biases',key,m)
