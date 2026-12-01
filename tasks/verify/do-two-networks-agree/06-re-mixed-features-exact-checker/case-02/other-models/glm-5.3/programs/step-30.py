# WHY: refined class analysis: canonical proportionality classes over ALL units of a layer
# (both networks), then per-class kind decisions. Also gather downstream-influence data.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))
def add(e,k,v):
    e[k]=e.get(k,F(0))+v
    if e[k]==0: del e[k]
def bounds(e,c,u):
    lo=c;hi=c
    for k,v in e.items():
        if k[0]=="x": hi+=abs(v);lo-=abs(v)
        else:
            uu=u[k]
            if v>0: hi+=v*uu
            else: lo+=v*uu
    return lo,hi

def make_classes(net_exprs):
    """classes over all units of both networks by exact proportionality"""
    varset=set()
    for N in ["A","B"]:
        for e,c in net_exprs[N]: varset|=set(e.keys())
    vlist=sorted(varset)
    key2cid={}; members=defaultdict(list); info={}
    for N in ["A","B"]:
        for idx,(e,c) in enumerate(net_exprs[N]):
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            if lead is None:
                s=F(1); key=(tuple(),c)
            else:
                s=abs(e[lead])
                key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            cid=key2cid.setdefault(key,len(key2cid))
            members[cid].append((N,idx,s))
    return members

# layer 1
L1={}
for N in ["A","B"]:
    lst=[]
    for i in range(256):
        e={}
        for j in range(16):
            w=toF(Dnet[N]["W1"][i,j])
            if w!=0: e[("x",j)]=w
        lst.append((e,toF(Dnet[N]["b1"][i])))
    L1[N]=lst
mem1=make_classes(L1)
print("L1 classes:",len(mem1))
# statuses per class coincide; verify
def status(e,c,u):
    lo,hi=bounds(e,c,u)
    return 0 if hi<=0 else (1 if lo>=0 else 2)
st1={}
for cid,mems in mem1.items():
    N,idx,s=mems[0]
    e,c=L1[N][idx]
    sts={status(*(L1[N2][i2]),{}) for N2,i2,_ in mems}
    st1[cid]=sts
print("L1 class status consistency:", all(len(v)==1 for v in st1.values()))
# count
cnt=defaultdict(int)
for cid,mems in mem1.items():
    nA=sum(1 for m in mems if m[0]=="A"); nB=len(mems)-nA
    cnt[(nA,nB,tuple(next(iter(st1[cid]))))]+=1
print("L1 (nA,nB,status) dist:", dict(sorted(cnt.items())))
