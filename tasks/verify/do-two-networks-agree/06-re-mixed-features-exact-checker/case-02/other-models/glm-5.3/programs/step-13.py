# WHY: layer 3 and output with the corrected g-variable substitution, exact rational arithmetic
from fractions import Fraction as F
import numpy as np, pickle
st=pickle.load(open("/work/c2.pkl","rb"))
out1=st["out1"];gexpr1=st["gexpr1"];u1=st["u1"];out2=st["out2"];gexpr2=st["gexpr2"];u2=st["u2"]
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
        lst=net_exprs.items()
    for N in ["A","B"]:
        lst=net_exprs[N];kind=[];group=[];scale=[]
        for e,c in lst:
            lo,hi=bounds(e,c,u)
            lo=c;hi=c
            for k,v in e.items():
                if k[0]=="x": hi+=abs(v);lo-=abs(v)
                else:
                    uu=u[k]
                    each_lo = uu if v<0 else 0
                    each_hi = uu if v>0 else 0
                    lo += v*each_lo; hi += v*each_hi
            if hi<=0: kind.append(0);group.append(-1);scale.append(F(1));continue
            if lo>=0: kind0=None; kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: =None
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            s=abs(e[lead]); key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    function_placeholder=None
    return out,gexpr
u1v={("g",1,gid):v for gid,v in u1.items()}
u2v={("g",2,gid):v for gid,v in u2.items()}
# layer 3
L3={}
for N in ["A","B"]:
    k,g,s=out2[N]
    lst=[]
    for i in range(256):
        e={}; c=toF(Dnet[N]["b3"][i])
        for j in range(256):
            w=toF(Dnet[N]["W3"][i,j])
            if w==0: continue
            kd=k[j]
            if kd==0: continue
            if kd==1:
                # need L2 exprs of N
                pass
            else:
                add(e,("g",2,g[j]), w*s[j])
        lst.append((e,c))
    L3[N]=lst
# need L2 exprs for kind-1 substitution: rebuild
L2={}
for N in ["A","B"]:
    k,g,s=out1[N]
    lst=[]
    for i in range(256):
        e={}; c=toF(Dnet[N]["b2"][i])
        for j in range(256):
            e_={}
            pass
        L2[N]=lst
print("placeholder - need to rebuild L2 with kind-1 substitution of L1 exprs")
