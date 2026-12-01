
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
