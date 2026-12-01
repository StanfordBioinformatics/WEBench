# WHY: continue L1 class analysis with fixed code, then layer 2 and 3 classes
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
            if v<0: lo+=v*uu
    return lo,hi
def status(e,c,u):
    lo,hi=bounds(e,c,u)
    return 0 if hi<=0 else (1 if lo>=0 else 2)
def make_classes(net_exprs):
    varset=set()
    for N in ["A","B"]:
        for e,c in net_exprs[N]: varset|=set(e.keys())
    vlist=sorted(varset)
    key2cid={}; members=defaultdict(list)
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
L1={}
for N in ["A","B"]:
    lst=[]
    i=0
    for i in range(256):
        e={}
        for j in range(16):
            w=toF(Dnet[N]["W1"][i,j])
            if w!=0: e[("x",j)]=w
        lst.append((e,toF(Dnet[nm] if False else N]["b1"][i])))
    L1[N]=lst
u0={}
mem1=make_classes(L1)
cnt=defaultdict(int)
bad=0
for cid,mems in mem1.items():
    sts={status(L1[N][i][0],L1[N][i][1],u0) for N,i,s in mems}
    if len(sts)>1: bad+=1
    nA=sum(1 for m in mems if m[0]=="A"); nB=len(mems)-nA
    cnt[(nA,nB,next(iter(sts)))] += 1
print("L1 classes:",len(mem1),"inconsistent:",bad)
print("L1 (nA,nB,status):", dict(sorted(cnt.items())))
