# WHY: comprehensive proportionality-class analysis per layer (within & across networks, sign-aware),
# plus detailed output difference breakdown. Pure weight algebra.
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

# forced classification with base scale = |leading coeff| (vlist sorted)
def classify_and_groups(net_exprs,u):
    varset=set()
    for N in ["A","B"]:
        for e,c in net_exprs[N]: varset|=set(e.keys())
    vlist=sorted(varset)
    classes={}  # canonical key -> gid
    out={}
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
            # sign-aware: also check if negative-proportional units get separate class (they do: key differs)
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
u1={("g",1,gid):max(F(0),bounds(ec,cc,{})[1]) for gid,(ec,cc) in gexpr1.items()}

def build(Wl,bl,kind,group,scale,gexpr,prev,lprev):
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
    L2[N]=build(Dnet[N]["W2"],Dnet[N]["b2"],k,g,s,gexpr1,L1[N],1)
u1v={("g",1,gid):v for gid,v in u1.items()}
out2,gexpr2=classify_and_groups(L2,u1v)
u2={("g",2,gid):max(F(0),bounds(ec,cc,u1v)[1]) for gid,(ec,cc) in gexpr2.items()}
L3={}
for N in ["A","B"]:
    k,g,s=out2[N]
    L3[N]=build(Dnet[N]["W3"],Dnet[N]["b3"],k,g,s,gexpr2,L2[N],2)
u12={**u1v,**{("g",2,gid):v for gid,v in u2.items()}}
out3,gexpr3=classify_and_groups(L3,u12)
u3={("g",3,gid):max(F(0),bounds(ec,cc,u12)[1]) for gid,(ec,cc) in gexpr3.items()}

# class membership stats
def class_stats(out,gexpr,label):
    mem=defaultdict(lambda: {"A":[], "B":[]})
    for N in ["A","B"]:
        k,gr,s=out[N]
        for i in range(256):
            if k[i]==2: mem[gr[i]][N].append(i)
    shared=sum(1 for g in mem if mem[g]["A"] and mem[g]["B"])
    aonly=sum(1 for g in mem if mem[g]["A"] and not mem[g]["B"])
    bonly=sum(1 for g in mem if mem[g]["B"] and not mem[g]["A"])
    print(f"{label}: classes={len(mem)} shared={shared} A-only={aonly} B-only={bonly}")
    # distribution of (nA,nB)
    dist=defaultdict(int)
    for g in mem:
        dist[(len(mem[g]["A"]),len(mem[g]["B"]))]+=1
    print("   (nA,nB) dist:", dict(sorted(dist.items())))
    return mem
mem1=class_stats(out1,gexpr1,"L1")
mem2=class_stats(out2,gexpr2,"L2")
mem3=class_stats(out3,gexpr3,"L3")

# output difference
def output_expr(N):
    k,g,s=out3[N]
    e={}; c=toF(Dnet[N]["b4"][0])
    for j in range(256):
        w=toF(Dnet[N]["W4"][0,j])
        if w==0: continue
        kd=k[j]
        if kd==0: continue
        if kd==1:
            ej,cj=L3[N][j]
            for kk,v in ej.items(): add(e,kk,w*v)
            c+=w*cj
        else:
            add(e,("g",3,g[j]), w*s[j])
    return e,c
ea,ca=output_expr("A"); eb,cb=output_expr("B")
bytype=defaultdict(int)
for k in set(ea)|set(eb):
    if ea.get(k,F(0))!=eb.get(k,F(0)): bytype[k[0] if isinstance(k,tuple) else k]+=1
print("output diff by var type:", dict(bytype), "const diff:", float(ca-cb))
print("x coeffs match:", all(ea.get(("x",i),F(0))==eb.get(("x",i),F(0)) for i in range(16)))
pickle.dump({"out1":out1,"gexpr1":gexpr1,"u1":u1,"out2":out2,"gexpr2":gexpr2,"u2":u2,
             "out3":out3,"gexpr3":gexpr3,"u3":u3,"mem3":dict(mem3),"mem2":dict(mem2),"mem1":dict(mem1)},
            open("/work/an1.pkl","wb"))
