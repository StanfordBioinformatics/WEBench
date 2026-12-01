# WHY: Build and validate a sparse, vectorized MT19937 fingerprint calculation for exact initialization recovery.
import numpy as np, time
from collections import Counter
S=np.load('/work/source.npz')
target=2448+624
needed=set()
def visit(k):
    if k in needed: return
    needed.add(k)
    if k>=624:
        visit(k-227);visit(k-624);visit(k-623)
visit(target)
base=sorted(k for k in needed if k<624)
nodes=sorted(k for k in needed if k>=624)
print('initial words needed',len(base),'recurrence nodes',len(nodes),'max base',max(base))
src = r'''
import numpy as np
TARGET=2448+624
NEEDED=set()
def _visit(k):
    if k in NEEDED:return
    NEEDED.add(k)
    if k>=624:
        _visit(k-227);_visit(k-624);_visit(k-623)
_visit(TARGET)
BASE=set(k for k in NEEDED if k<624)
NODES=sorted(k for k in NEEDED if k>=624)
USES={k:0 for k in NEEDED}
for k in NODES:
    for d in (k-227,k-624,k-623): USES[d]+=1
def fingerprint(seeds):
    cur=np.asarray(seeds,dtype=np.uint32).copy()
    vals={}
    if 0 in BASE: vals[0]=cur.copy()
    for i in range(1,max(BASE)+1):
        cur=np.uint32(1812433253)*(cur^(cur>>np.uint32(30)))+np.uint32(i)
        if i in BASE:vals[i]=cur.copy()
    uses=USES.copy()
    for k in NODES:
        y=(vals[k-624]&np.uint32(0x80000000))|(vals[k-623]&np.uint32(0x7fffffff))
        vals[k]=vals[k-227]^(y>>np.uint32(1))^((y&np.uint32(1))*np.uint32(0x9908b0df))
        for d in (k-227,k-624,k-623):
            uses[d]-=1
            if uses[d]==0:del vals[d]
    y=vals[TARGET]
    y=y^(y>>np.uint32(11))
    y=y^((y<<np.uint32(7))&np.uint32(0x9d2c5680))
    y=y^((y<<np.uint32(15))&np.uint32(0xefc60000))
    y=y^(y>>np.uint32(18))
    return y
'''
open('/work/mtfinger.py','w').write(src)
exec(src)
test=np.array([0,1,2,10001,123456789,4294967295],dtype=np.uint32)
v=fingerprint(test)
ref=np.array([np.random.RandomState(int(seed)).randint(0,2**32,size=2449,dtype=np.uint32)[-1] for seed in test])
print('sparse outputs',v,'reference',ref,'equal',np.array_equal(v,ref))
t=time.time()
for start in range(1000000,2000000,10000):
    v=fingerprint(np.arange(start,start+10000,dtype=np.uint32))
print('million-seed benchmark seconds',time.time()-t)
