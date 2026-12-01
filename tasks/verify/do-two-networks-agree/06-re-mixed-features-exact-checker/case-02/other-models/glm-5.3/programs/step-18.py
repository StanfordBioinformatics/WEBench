# WHY: rerun pipeline with merged u dicts (u1 and u2) for layer-3 bounds
from fractions import Fraction as F
import numpy as np, pickle
exec(open("/work/_last_block.py").read()) if False else None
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
        coefs={v:key[0][i] for i,v in enumerate(vlist) if key[0][i]!=0}
        gexpr[gid]=(coefs,key[1])
    return out,gexpr
# layer 1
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
out1,gexpr1=classify_joint(L1,{})
u1={("g",1,gid):max(F(0),bounds(ec,cc,{})[1]) for gid,(ec,cc) in gexpr1.items()}
print("L1 groups",len(gexpr1))
# layer 2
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
out2,gexpr2=classify_joint(L2,u1)
u2={("g",2,gid):max(F(0),bounds(ec,cc,u1)[1]) for gid,(ec,cc) in gexpr2.items()}
u12={**u1,**u2}
print("L2 groups",len(gexpr2))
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
                ej,cj=L2[N][j]
                for kk,v in ej.items(): add(e,kk,w*v)
                c+=w*cj
            else:
                add(e,("g",2,g[j]), w*s[j])
        lst.append((e,c))
    L3[N]=lst
out3,gexpr3=classify_joint(L3,u12)
u3={("g",3,gid):max(F(0),bounds(ec,cc,u12)[1]) for gid,(ec,cc) in gexpr3.items()}
print("L3 groups",len(gexpr3))
for l,o in [(1,out1),(2,out2),(3,out3)]:
    for N in ["A","B"]:
        k=o[N][0]
        print("layer",l,N,"k0/k1/k2:",sum(1 for x in k if x==0),sum(1 for x in k if x==1),sum(1 for x in k if x==2))
# output
Y={}
for N in ["A","B"]:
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
    Y[N]=(e,c)
ea,ca=Y["A"]; eb,cb=Y["B"]
keys=set(ea)|set(eb)
diff=[(k,ea.get(k,F(0)),eb.get(k,F(0))) for k in keys if ea.get(k,F(0))!=eb.get(k,F(0))]
print("outputs identical:", (ca==cb) and not diff)
print("const A",float(ca),"const B",float(cb),"ndiff",len(diff))
for d in diff[:12]: print(d[0], float(d[1]), float(d[2]))
pickle.dump({"out1":out1,"gexpr1":gexpr1,"u1":u1,"out2":out2,"gexpr2":gexpr2,"u2":u2,
             "out3":out3,"gexpr3":gexpr3,"u3":u3,
             "L3":{N:[({k:str(v) for k,v in e.items()},str(c)) for e,c in L3[N]] for N in L3},
             "L2":{N:[({k:str(v) for k,v in e.items()},str(c)) for e,c in L2[N]] for N in L2}},
            open("/work/c5.pkl","wb"))
