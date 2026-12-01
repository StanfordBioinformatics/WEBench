# WHY: clean class-structure analysis (rewritten carefully)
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
    classes={};out={"A":([],[],[]),"B":([],[],[])}
    for N in ["A","B"]:
        for e,c in net_exprs[N]:
            lo,hi=bounds(e,c,u)
            kind,group,scale=out[N]
            if hi<=0:
                kind.append(0);group.append(None);scale.append(F(1));continue
            if lo>=0:
                kind.append(1);group.append(None);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0:
                    lead=v;break
            s=abs(e[lead])
            key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in classes: classes[key]=len(classes)
            kind.append(2);group.append(classes[key]);scale.append(s)
    gexpr={}
    for key,gid in classes.items():
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr
L1={}
for N in ["A","B"]:
    lst=[]
    for i in range(64):  # smoke test with subset
        e={}
        for j in range(16):
            w=toF(Dnet[N]["W1"][i,j])
            if w!=0: e[("x",j)]=w
        lst.append((e,toF(Dnet[N]["b1"][i])))
    L1[N]=lst
out1,gexpr1=classify_and_groups(L1,{})
print("smoke ok, groups found:", len(gexpr1))
