# WHY: debug the KeyError - print u1 keys vs groups referenced by L2
from fractions import Fraction as F
import numpy as np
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
            if lo>=0: kind.append(1);group.append(None);scale.append(None);continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            s=abs(e[lead])
            key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in classes: classes[key]=len(classes)
            kind.append(2);group.append(classes[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in classes.items():
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr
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
out1,gexpr1=classify_and_groups(L1,{})
print("gexpr1 gids:", min(gexpr1), max(gexpr1), len(gexpr1))
u1={("g",1,gid):max(F(0),bounds(ec,cc,{})[1]) for gid,(ec,cc) in gexpr1.items()}
print("u1 keys sample:", sorted(u1)[:5], len(u1))
def build(Wl,bl,kind,group,scale,prev,lprev):
    res=[]
    for i in range(Wl.shape[0]):
        e={}; c=toF(bl[i])
        for j in range(Wl.shape[1]):
            w=toF(Wl[i,j])
            if w==0: continue
            kd=kind[j]
            if kd==0: continue
            if kd==1:
                ej,cj=prev[j]
                for k,v in ej.items(): add(e,k,w*v)
                c+=w*cj
            else:
                add(e,("g",lprev,group[j]), w*scale[j])
        res.append((e,c))
    return res
L2={}
for N in ["A","B"]:
    k,g,s=out1[N]
    L2[N]=build(Dnet[N]["W2"],Dnet[N]["b2"],k,g,s,L1[N],1)
used=set()
for N in ["A","B"]:
    for e,c in L2[N]:
        for k in e: 
            if k[0]=="g": used.add(k)
missing=used-set(u1)
print("used groups:", len(used), "missing from u1:", missing)
