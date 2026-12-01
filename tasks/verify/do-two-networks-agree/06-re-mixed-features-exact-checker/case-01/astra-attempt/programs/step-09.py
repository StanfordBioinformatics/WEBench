# WHY: Prepare fixed LP-derived candidates and align later-layer symbolic expressions
# using weight coefficients only.
import numpy as np, pickle, math
from fractions import Fraction
from collections import Counter
from functools import reduce
pts=np.load('/work/cap_candidates.npy')
for j in range((len(pts)+7)//8):
    np.save(f'/work/cap_batch{j}.npy',pts[8*j:8*j+8])
with open('/work/symbolic.pkl','rb') as f: d=pickle.load(f)
keysall=[]; memall=[]
for l,h in enumerate(d['hist']):
    ks=[None]*len(h['keys'])
    for key,k in h['keys'].items(): ks[k]=key
    keysall.append(ks)
    ms=[set() for _ in ks]
    for N in 'AB':
        for i in range(256):
            if d['kinds'][N][l,i]==2:
                ms[int(d['groups'][N][l,i])].add(N)
    memall.append(ms)
ks=keysall[1]; ms=memall[1]
aa=[k for k in range(len(ks)) if ms[k]=={'A'}]
bb=[k for k in range(len(ks)) if ms[k]=={'B'}]
ar=np.array([ks[k] for k in aa],float); br=np.array([ks[k] for k in bb],float)
ar/=np.linalg.norm(ar,axis=1)[:,None]; br/=np.linalg.norm(br,axis=1)[:,None]
matches=(ar@br.T).argmax(axis=1)
assert len(set(matches))==len(matches)
pairs2=[]
for i,j in enumerate(matches):
    a,b=aa[i],bb[j]
    ratio,n=Counter(Fraction(v,w) for v,w in zip(ks[a],ks[b]) if v and w).most_common(1)[0]
    residual=tuple(Fraction(v)-ratio*w for v,w in zip(ks[a],ks[b]))
    assert ratio>0 and all(v>=0 for v in residual)
    assert all(v==0 for v in residual[:17])
    pairs2.append((a,b,ratio,residual))
print('L2 matched pairs',len(pairs2),'ratios',Counter(str(p[2]) for p in pairs2),
      'residual supports',Counter(sum(v!=0 for v in p[3]) for p in pairs2))
# Under the hypothetical equality g2_B = g2_A / ratio, map B-only variables to A.
off2=d['hist'][1]['d']
off3=d['hist'][2]['d']
map2={b:(a,ratio) for a,b,ratio,r in pairs2}
mapped=[]
for key in keysall[2]:
    row=list(map(Fraction,key))
    for b,(a,ratio) in map2.items():
        row[off2+a]+=row[off2+b]/ratio
        row[off2+b]=Fraction(0)
    # Primitive integer normalization, retaining the relation to the original g3.
    den=1
    for v in row: den=math.lcm(den,v.denominator)
    ints=[int(v*den) for v in row]
    gcd=reduce(math.gcd,map(abs,ints))
    mapped.append((tuple(v//gcd for v in ints),Fraction(gcd,den)))
buckets={}
for k,(key,scale) in enumerate(mapped):
    buckets.setdefault(key,[]).append(k)
print('L3 aligned bucket sizes',Counter(map(len,buckets.values())))
print('L3 matched network types',Counter(''.join(sorted(set().union(*(memall[2][k] for k in vs))))
                                        for vs in buckets.values()))
pairs3=[]
for key,vs in buckets.items():
    a=[k for k in vs if memall[2][k]=={'A'}]
    b=[k for k in vs if memall[2][k]=={'B'}]
    if len(a)==len(b)==1:
        a,b=a[0],b[0]
        pairs3.append((a,b,mapped[a][1]/mapped[b][1]))
with open('/work/alignment.pkl','wb') as f:
    pickle.dump(dict(keys=keysall,members=memall,pairs2=pairs2,pairs3=pairs3),f)
print('Saved',len(pairs3),'L3 pairs and 16 candidate batches.')
