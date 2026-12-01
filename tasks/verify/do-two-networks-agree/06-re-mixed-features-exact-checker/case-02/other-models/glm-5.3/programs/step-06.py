# WHY: Build layer-by-layer affine expressions in exact rational arithmetic,
# classify each hidden unit (dead / always-on / shared group), and check whether
# the two networks' expressions match, per the CHECK rules.
from fractions import Fraction as F
import numpy as np

def toF(a):
    return F(a).limit_denominator(10**15) if False else F(float(a))

nets = {}
for N in ["A","B"]:
    nets[N] = {k[2:]: W[N+"_"+k[2:]] for k in []}
AW,BW = {}, {}
for N in ["A","B"]:
    d = {}
    for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]:
        d[nm] = W[N+"_"+nm]
    if N=="A": AW=d
    else: BW=d

XVARS = [("x",i) for i in range(16)]

def bounds(expr, const, u1, u2):
    lo = const; hi = const
    for k,c in expr.items():
        if k[0]=="x":
            hi += abs(c); lo -= abs(c)
        elif k[0]=="g":
            l,gr = k[1],k[2]
            uu = u1.get(k) if l==1 else u2.get(k)
            if c>0: hi += c*uu
            else: lo += c*uu
        else:
            raise
    return lo,hi

def classify(exprs, u1, u2):
    """exprs: list of (expr dict, const) for one layer of one net.
    Returns kinds, groups, scales, canonical e-expressions per group."""
    # ordered var list
    varset = set()
    for e,c in exprs:
        varset |= set(e.keys())
    vlist = XVARS + sorted([v for v in varset if v[0]!="x"])
    kind=[]; group=[]; scale=[]; eexpr={}
    for e,c in exprs:
        lo,hi = bounds(e,c,u1,u2)
        if hi <= 0:
            kind.append(0); group.append(-1); scale.append(F(1)); continue
        if lo >= 0:
            kind.append(1); group.append(-1); scale.append(F(1)); continue
        # kind 2: canonicalize
        lead = None
        for v in vlist:
            if e.get(v, F(0)) != 0:
                lead = v; break
        if lead is None:
            # constant-only expr with hi>0, lo<0
            s = F(1)
            key = (tuple(), c/s)
        else:
            s = abs(e[lead])
            coefs = tuple(e.get(v,F(0))/s for v in vlist)
            key = (coefs, c/s)
        kind.append(2)
        if key not in eexpr:
            eexpr[key] = len(eexpr)
        group.append(eexpr[key]); scale.append(s)
    # build canonical e expressions keyed by group id
    gexpr = {}
    for key,gid in eexpr.items():
        vlist2 = vlist
        if len(key[0])>0:
            coefs = dict(zip(vlist2, key[0]))
        else:
            coefs = {}
        gexpr[gid] = (coefs, key[1])
    return kind, group, scale, gexpr, vlist

# layer 1
u1 = {}; u2 = {}
layer_data = {}
for N,D in [("A",AW),("B",BW)]:
    exprs=[]
    for i in range(256):
        e = {("x",j): toF(D["W1"][i,j]) for j in range(16)}
        e = {k:v for k,v in e.items() if v!=0}
        exprs.append((e, toF(D["b1"][i])))
    layer_data[N] = exprs

# combine both nets for layer 1 to get consistent groups & u bounds
# do classification per net but with a shared group dictionary: easier: classify jointly
def classify_joint(net_exprs, u1, u2):
    """net_exprs: dict N -> list of (expr,const). Shared groups."""
    varset=set()
    for N,lst in net_exprs.items():
        for e,c in lst: varset |= set(e.keys())
    vlist = XVARS + sorted([v for v in varset if v[0]!="x"])
    eexpr={}
    out={}
    for N,lst in net_exprs.items():
        kind=[];group=[];scale=[]
        for e,c in lst:
            lo,hi = bounds(e,c,u1,u2)
            if hi<=0: kind.append(0);group.append(-1);scale.append(F(1));continue
            if lo>=0: kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            if lead is None:
                s=F(1); key=(tuple(),c/s)
            else:
                s=abs(e[lead]); key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        if len(key[0])>0: coefs=dict(zip(vlist,key[0]))
        else: coefs={}
        gexpr[gid]=(coefs,key[1])
    return out, gexpr, vlist

out1, gexpr1, vlist1 = classify_joint(layer_data, u1, u2)
# compute u for layer-1 groups
for gid,(ec,cc) in gexpr1.items():
    hi = cc + sum(abs(v) for v in ec.values())
    u1[gid] = max(F(0), hi)
print("layer1 groups:", len(gexpr1))
for N in ["A","B"]:
    k,gr,s = out1[N]
    print(N, "kind0:",sum(1 for x in k if x==0),"kind1:",sum(1 for x in k if x==1),"kind2:",sum(1 for x in k if x==2))

import pickle
pickle.dump({"out1":out1,"gexpr1":gexpr1,"u1":u1}, open("/work/l1.pkl","wb"))
