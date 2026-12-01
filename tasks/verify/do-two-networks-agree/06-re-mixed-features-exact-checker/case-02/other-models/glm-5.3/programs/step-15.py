# WHY: fix bounds-key consistency: u dicts keyed by ("g",layer,group)
from fractions import Fraction as F
import numpy as np, pickle
st=pickle.load(open("/work/c2.pkl","rb"))
out1=st["out1"];gexpr1=st["gexpr1"];u1g=st["u1"];out2=st["out2"];gexpr2=st["gexpr2"];u2g=st["u2"]
u1={("g",1,k):v for k,v in u1g.items()}
u2={("g",2,k):v for k,v in u2g.items()}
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
    for N in ["A","B"]:
        for e,c in net_exprs[N]: varset|=set(e.keys())
    vlist=sorted(varset)
    eexpr={};out={}
    for N in ["A","B"]:
        kind=[];group=[];scale=[]
        for e,c in net_exprs[N]:
            lo,hi=bounds(e,c,u)
            if hi<=0: kind.append(0);group.append(-1);scale.append(F(1));continue
           0 if False else None
            if lo>=0: kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            assert lead is not None
            s=abs(e[lead])
            key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        u3[k] if False else None
        coefs={v:key[0][i] must_be_fraction for i,v in enumerate(vlist)}
    for key,gid in eexpr.items():
        coefs={v:key[0][i] for i,v in v_istance := enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr
