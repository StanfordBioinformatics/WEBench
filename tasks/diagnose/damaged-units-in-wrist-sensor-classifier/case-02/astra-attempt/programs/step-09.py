# WHY: Test algebraic PRNG identities among stored weight values; this uses no inputs or network behavior.
import numpy as np
z=np.load('/work/source.npz'); C=z['W3']; B=z['W2']
for j in np.argsort(np.linalg.norm(C,axis=0))[:12]:
    print('small W3 column',j,'norm',np.linalg.norm(C[:,j]),'W2 bias',z['b2'][j],
          'W2 range',B[j].min(),B[j].max(),
          'grid fraction',np.mean(np.abs(C[:,j]*2**27-np.rint(C[:,j]*2**27))<1e-8))
def temper(x):
    x ^= x>>11
    x ^= (x<<7)&0x9d2c5680
    x ^= (x<<15)&0xefc60000
    x ^= x>>18
    return x&0xffffffff
def twist(a,b,c):
    v=(a&0x80000000)|(b&0x7fffffff)
    return c^(v>>1)^(0x9908b0df if (v&1) else 0)
cols=[]
for k in range(96):
    a=(1<<k) if k<32 else 0
    b=(1<<(k-32)) if 32<=k<64 else 0
    c=(1<<(k-64)) if k>=64 else 0
    vals=[temper(a)&0xffffff,temper(b)&0xffffff,temper(c)&0xffffff,temper(twist(a,b,c))&0xffffff]
    cols.append(sum(v<<(24*j) for j,v in enumerate(vals)))
# Solve for the left nullspace of the 96x96 binary matrix.
rows=[sum(((cols[c]>>r)&1)<<c for c in range(96)) for r in range(96)]
basis={}; checks=[]
for r,x in enumerate(rows):
    tag=1<<r
    while x:
        p=x.bit_length()-1
        if p in basis: x^=basis[p][0]; tag^=basis[p][1]
        else: basis[p]=(x,tag); break
    if not x: checks.append(tag)
print('MT consistency constraints:',len(checks))
v=np.concatenate([z[k].ravel() for k in ['W3','b3','W4','b4']])
q=(v+.0625)*2**27
eligible=(np.abs(q-np.rint(q))<1e-8)&(q>=0)&(q<2**24)
ints=np.rint(q).astype(np.int64)
indices=np.flatnonzero(eligible[:-624]&eligible[1:-623]&eligible[397:-227]&eligible[624:])
passed=[]
for n in indices:
    ys=[int(ints[n+d]) for d in [0,1,397,624]]
    packed=sum(y<<(24*j) for j,y in enumerate(ys))
    if all((packed&c).bit_count()%2==0 for c in checks):
        passed.append(int(n))
print('eligible quadruples',len(indices),'passed',len(passed),'random expectation',len(indices)/2**len(checks))
print('first passed',passed[:50])
np.savez('/work/mt_checks.npz',eligible=eligible,ints=ints,passed=np.array(passed),indices=indices,checks=np.array([str(c) for c in checks]))
