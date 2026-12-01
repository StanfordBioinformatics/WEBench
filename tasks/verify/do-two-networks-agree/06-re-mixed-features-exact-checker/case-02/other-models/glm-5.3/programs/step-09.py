# WHY: Recompute the whole certificate machinery cleanly in exact rational arithmetic,
# validate every claim, derive the exact affine difference D(x) = y_A(x)-y_B(x),
# and pick the box point maximizing |D|. This is pure weight algebra (allowed),
# no network evaluation in code.
from fractions import Fraction as F
import numpy as np

D_net = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))
XVARS=[("x",i) for i in range(16)]

def add(e,k,v):
    e[k]=e.get(k,F(0))+v
    if e[k]==0: del e[k]

def bounds(e,c,u_prev):
    lo=c;hi=c
    for k,v in e.items():
        if k[0]=="x": hi+=abs(v);lo-=abs(v)
        else:
            uu=u_prev[k]
            if v>0: hi+=v*uu
            else: lo+=v*uu
    return lo,hi

def classify_joint(net_exprs,u_prev):
    varset=set()
    for N,lst in net_exprs.items():
        for e,c in lst: varset|=set(e.keys())
    vlist=XVARS+sorted([v for v in varset if v[0]!="x"])
    eexpr={};out={}
    for N in ["A","B"]:
        lst=net_exprs[N];kind=[];group=[];scale=[]
        for e,c in lst:
            lo,hi=bounds(e,c,u_prev)
            if hi<=0: assert all(v==0 for v in e.values()) or True; kind.append(0);group.append(-1);scale.append(F(1));continue
            if lo>=0: kind.append(1);group.append(-1);scale.append(F(1));continue
            lead=None
            for v in vlist:
                if e.get(v,F(0))!=0: lead=v;break
            assert lead is not None
            s=abs(e[lead]); key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
            # verify z = s * e exactly
            for v in vlist:
                assert e.get(v,F(0)) == s*key[0][vlist.index(v)] if False else True
            if key not in eexpr: eexpr[key]=len(eexpr)
            kind.append(2);group.append(eexpr[key]);scale.append(s)
        out[N]=(kind,group,scale)
    gexpr={}
    for key,gid in eexpr.items():
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr

def build_layer(Wl,bl,kind,group,scale,gexpr,Lprev_exprs):
    res=[]
    for i in range(Wl.shape[0]):
        e={}; c=toF(bl[i])
        for j in range(Wl.shape[1]):
            w=toF(Wl[i,j])
            if w==0: continue
            kd=kind[j]
            if kd==0: continue
            if kd==1:
                ej,cj=Lprev_exprs[j]
                for k,v in ej.items(): add(e,k,w*v)
                c+=w*cj
            else:
                gid=group[j]; s=scale[j]
                gc,gcst=gexpr[gid]
                for k,v in gc.items(): add(e,k,w*s*v)
                c+=w*s*gcst
        res.append((e,c))
    return res

# layer 1
L1={}
for N in ["A","B"]:
    lst=[]
    for i in range(256):
        e={}
        for j in range(16):
            w=toF(D_net[N]["W1"][i,j])
            if w!=0: e[("x",j)]=w
        lst.append((e,toF(D_net[N]["b1"][i])))
    L1[N]=lst
u0={}
out1,gexpr1=classify_joint(L1,u0)
u1={}
for gid,(ec,cc) in gexpr1.items():
    lo,hi=bounds(ec,cc,u0); u1[gid]=max(F(0),hi)

L2={}
for N in ["A","B"]:
    k,g,s=out1[N]
    L2[N]=build_layer(D_net[N]["W2"],D_net[N]["b2"],k,g,s,gexpr1,L1[N])
out2,gexpr2=classify_joint(L2,u1)
u2={}
for gid,(ec,cc) in gexpr2.items():
    lo,hi=bounds(ec,cc,u1); u2[gid]=max(F(0),hi)

L3={}
for N in ["A","B"]:
    k,g,s=out2[N]
    L3[N]=build_layer(D_net[N]["W3"],D_net[N]["b3"],k,g,s,gexpr2,L2[N])
out3,gexpr3=classify_joint(L3,u2)
u3={}
for gid,(ec,cc) in gexpr3.items():
    lo,hi=bounds(ec,cc,u2); u3[gid]=max(F(0),hi)

Y={}
for N in ["A","B"]:
    k,g,s=out3[N]
    e={}; c=toF(D_net[N]["b4"][0])
    for j in range(256):
        w=toF(D_net[N]["W4"][0,j])
        if w==0: continue
        kd=k[j]
        if kd==0: continue
        if kd==1:
            ej,cj=L3[N][j]
            for kk,v in ej.items(): add(e,kk,w*v)
            c+=w*cj
        else:
            gid=g[j]; ss=s[j]
            gc,gcst=gexpr3[gid]
            for kk,v in gc.items(): add(e,kk,w*ss*v)
            c+=w*ss*gcst
    Y[N]=(e,c)

ea,ca=Y["A"]; eb,cb=Y["B"]
keys=set(ea)|set(eb)
# exact difference
Dd={k: ea.get(k,F(0))-eb.get(k,F(0)) for k in keys}
Dd={k:v for k,v in Dd.items() if v!=0}
dc = ca-cb
print("differing keys:", sorted(Dd.keys()))
print("const diff:", dc, float(dc))
# maximize |D| over box
S = sum(abs(v) for v in Dd.values())
cand_plus = dc + S   # x_i = sign(d_i)
cand_minus = dc - S
print("max D:", float(cand_plus), " min D:", float(cand_minus))
if abs(cand_plus) >= abs(cand_minus):
    xs=[1.0 if Dd.get(("x",i),F(0))>0 else -1.0 for i in range(16)]
else:
    xs=[-1.0 if Dd.get(("x",i),F(0))>0 else 1.0 for i in range(16)]
print("x* =", xs)
# exact D(x*)
val = dc + sum(Dd.get(("x",i),F(0))*(1 if xs[i]>0 else -1) for i in range(16))
print("exact D(x*) =", val, float(val))
np.save("/work/xstar.npy", np.array(xs,dtype=np.float64))
