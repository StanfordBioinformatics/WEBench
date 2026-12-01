# WHY: continue layer by layer to layer 3 and the output, using exact rational arithmetic
from fractions import Fraction as F
import numpy as np, pickle
st = pickle.load(open("/work/l1.pkl","rb"))
out1 = st["out1"]; gexpr1 = st["gexpr1"]; u1 = st["u1"]
AW = {nm: W["A_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]}
BW = {nm: W["B_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]}
XVARS=[("x",i) for i in range(16)]
def toF(a): return F(float(a))
def bounds(e,c,u_prev,ux=1):
    lo=c;hi=c
    for k,v in e.items():
        if k[0]=="x": hi+=abs(v);lo-=abs(v)
        else:
            uu=u_prev[k]
            if v>0: hi+=v*uu
            else: lo+=v*uu
    return lo,hi
def classify_joint(net_exprs, u_prev, vlist_prev):
    varset=set()
    for N,lst in net_exprs.items():
        for e,c in lst: varset|=set(e.keys())
    vlist = XVARS + sorted([v for v in varset if v[0]!="x"])
    eexpr={};out={}
    for N in ["A","B"]:
        lst=net_exprs[N]
        kind=[];group=[];scale=[]
        for e,c in lst:
            lo,hi=bounds(e,c,u_prev)
            if hi<=0: kind.append(0);group.append(-1);scale.append(F(1));continue
            if lo>=0: kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            if lead is None:
                s=F(1);key=(tuple(),c/s)
            else:
                s=abs(e[lead]);key=(tuple(e.get(v,F(0))/s for v in vlist),c/s)
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        coefs = dict(zip(vlist,key[0])) if len(key[0])>0 else {}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr,vlist

def build_layer(Wl, bl, kind, group, scale, gexpr, layer_idx):
    """returns list of (expr dict, const) with units of layer-1 replaced per kind"""
    exprs=[]
    for i in range(Wl.shape[0]):
        e={}; c=toF(bl[i])
        for j in range(Wl.shape[1]):
            w=toF(Wl[i,j])
            if w==0: continue
            kd=kind[j]
            if kd==0: continue
            elif kd==1:
                # add w * (pre-activation expr of unit j): need stored exprs
                pass
            else:
                pass
        exprs.append((e,c))
    return exprs

# Instead: store full pre-activation expressions per unit (needed for kind-1 substitution).
def full_exprs_l1(D):
    res=[]
    for i in range(256):
        e={("x",j):toF(D["W1"][i,j]) for j in range(16)}
        e={k:v for k,v in e.items() if v!=0}
        res.append((e,toF(D["b1"][i])))
    return res
L1e = {"A":full_exprs_l1(AW),"B":full_exprs_l1(BW)}

def build_layer2(Wl,bl,kindL1,groupL1,scaleL1,gexprL1,L1exprs):
    res=[]
    for i in range(Wl.shape[0]):
        e={}; c=toF(bl[i])
        for j in range(Wl.shape[1]):
            w=toF(Wl[i,j])
            if w==0: continue
            kd=kindL1[j]
            if kd==0: continue
            if kd==1:
                ej,cj=L1exprs[j]
                for k,v in ej.items(): e[k]=e.get(k,F(0))+w*v
                c+=w*cj
            else:
                gid=groupL1[j]
                gc,gcst=gexprL1[gid]
                for k,v in gc.items(): e[k]=e.get(k,F(0))+w*scaleL1[j]*v
                c+=w*scaleL1[j]*gcst
        res.append((e,c))
    return res
L2exprs={}
for N,D in [("A",AW),("B",BW)]:
    k,g,s=out1[N]
    L2exprs[N]=build_layer2(D["W2"],D["b2"],k,g,s,gexpr1,L1e[N])
out2,gexpr2,vlist2 = classify_joint(L2exprs, u1, None)
u2={}
for gid,(ec,cc) in gexpr2.items():
    lo,hi=bounds(ec,cc,u1)
    u2[gid]=max(F(0),hi)
print("layer2 groups:",len(gexpr2))
for N in ["A","B"]:
    k=g=s=None
    k,g,s=out2[N]
    print(N,"kind0:",sum(1 for x in k if x==0),"kind1:",sum(1 for x in k if x==1),"kind2:",sum(1 for x in k if x==2))
pickle.dump({"out1":out1,"gexpr1":gexpr1,"u1":u1,"out2":out2,"gexpr2":gexpr2,"u2":u2,
             "L1e":{N:[( {k:str(v) for k,v in e.items()},str(c)) for e,c in L1e[N]] for N in L1e},
             "L2exprs":{N:[({k:str(v) for k,v in e.items()},str(c)) for e,c in L2exprs[N]] for N in L2exprs},
             }, open("/work/l2.pkl","wb"))
