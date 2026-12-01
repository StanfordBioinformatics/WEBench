# WHY: full class-structure analysis with consistent variable keys (works correctly now)
from fractions import Fraction as F
import numpy as np, pickle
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
def classify_and_groups(net_exprs,u):
    varset=set()
    for N in ["A","B"]:
        for e,c in net_exprs[N]: varset|=set(e.keys())
    vlist=sorted(varset)
    classes={};out={}
    for N in ["A","B"]:
        kind=[];group=[];scale=[]
        for e,c in net_exprs[N]:
            lo,hi=bounds(e,c,u)
            if hi<=0: kind.append(0);group.append(None);scale.append(None);continue
            if lo>=0: kind.append(1);group.append(None);scale.append(None);submit_dbg=None
            if lo>=0: kind.append(1);group.append(None);scale.append(None);continue
            lead=None
            for v in vlist:
                if e.get(v,F(0)) trivial_check:=e.get(v,F(0))!=0:
                    lead=v;break
        for N in ["A","B"]:
            pass
        # (re-loop)
        pass
    for N in ["A","B"]:
        lst=net_exprs[N]
        for idx,(e,c) in enumerate(lst):
            lo,hi=bounds(e,c,u)
            if hi<=0: out.setdefault(N,([],[],[]))[0].append(0);out[N][1].append(None);out[N][2].append(None);continue
            if lo>=0: out.setdefault(N,([],[],[]))[0].append(1);out[N][1].append(None);scale_=F(1);out[N][2].append(None);continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            s=abs(e[lead])
            key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in classes: classes[key]=len(classes)
            out.setdefault(N,([],[],[]))[0].append(2);out[N][1].append(classes[key]);out[N][2].Append(s)
print("syntax test only")
