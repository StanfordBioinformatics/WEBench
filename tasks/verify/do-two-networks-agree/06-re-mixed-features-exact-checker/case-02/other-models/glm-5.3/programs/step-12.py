# WHY: Correct certificate construction: kind-2 units contribute scale*g[l-1,group] (a VARIABLE),
# not the linear expression. Exact rational arithmetic throughout.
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
def classify_joint(net_exprs,u):
    varset=set()
    for N,lst in net_exprs.items():
        for e,c in lst: varset|=set(e.keys())
    vlist=sorted(varset)
    eexpr={};out={}
    for N in ["A","B"]:
        lst=net_exprs[N];kind=[];group=[];scale=[]
        for e,c in lst:
            lo,hi=bounds(e,c,u)
            if hi<=0: kind.append(0);group.append(-1);scale.append(F(1));continue
            if lo>=0: kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            assert lead is not None, "const expr with mixed bounds"
            s=abs(e[lead]); key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr,vlist
def build_layer(Wl,bl,kind,group,scale,lprev):
    """lprev index: 1-based layer of the units below"""
    res=[]
    for i in range(Wl.shape[0]):
        e={}; c=toF(bl[i])
        for j in range(Wl.shape[1]):
            w=toF(Wl[i,j])
            if w==0: continue
            kd=kind[j]
            if kd==0: continue
            if kd==1:
                ej,cj=EXPR[kd_layer][j]  # placeholder
            add(e,("g",lprev,group[j]), w*scale[j])
        res.append((e,c))
    return res
# --- layer 1 ---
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
u0={}
out1,gexpr1,vl1=classify_joint(L1,u0)
u1={}
for gid,(ec,cc) in gexpr1.items():
    lo,hi=bounds(ec,cc,u0); u1[gid]=max(F(0),hi)
print("L1 groups:",len(gexpr1))
# --- layer 2 ---
L2={}
for N in ["A","B"]:
    k,g,s=out1[N]
    lst=[]
    for i in range(256):
        e={}; c=toF(Dnet[N]["b2"][i])
        for j in range(256):
            w=toF(Dnet[N]["W2"][i,j])
            if w==0: continue
            kd=k[j]
            if kd==0: continue
            if kd==1:
                ej,cj=L1[N][j]
                for kk,v in ej.items(): add(e,kk,w*v)
                c+=w*cj
            else:
                add(e,("g",1,g[j]), w*s[j])
        lst.append((e,c))
    L2[N]=lst
u1v={("g",1,gid):v for gid,v in u1.items()}
out2,gexpr2,vl2=classify_joint(L2,u1v)
u2={}
for gid,(ec,cc) in gexpr2.items():
    lo,hi=bounds(ec,cc,u1v); u2[gid]=max(F(0),hi)
print("L2 groups:",len(gexpr2))
for N in ["A","B"]:
    k,g,s=out2[N]
    print(N,"L2 kind0/1/2:",sum(1 for x in k if x==0),sum(1 for x in k if x==1),sum(1 for x in k if x==2))
import pickle
pickle.dump({"out1":out1,"gexpr1":gexpr1,"u1":u1,"out2":out2,"gexpr2":gexpr2,"u2":u2},open("/work/c2.pkl","wb"))
