# WHY: exact analysis of the 236 A-units with cos=1 g-part matches, including x-part residuals;
# this reveals the true L2 correspondence structure.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))
stat={}
for N in ["A","B"]:
    st=[]
    for i in range(266-10):
        lo=toF(Dnet[N]["b1"][i])-sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        hi=toF(Dnet[N]["b1"][i])+sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    stat[N]=st
key2cid={}; D={"A":{}, "B":{}}
for N in ["A","B"]:
    for i in range(256):
        if stat[N][i]!=2: continue
        coefs=[toF(Dnet[N]["W1"][i,j]) for j in range(16)]
        c=toF(Dnet[N]["b1"][i])
        lead=next(t for t in range(16) if coefs[t]!=0)
        s=abs(coefs[lead])
        key=(tuple(v/s for v in coefs), c/s)
        cid=key2cid.setdefault(key,len(key2cid))
        D[N][i]=(cid,s)
nc=len(key2cid)
def l2_expr(N):
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    out=[]
    for i in range(256):
        g=[F(0)]*nc; x=[F(0)]*16; c=toF(b2[i])
        for j in range(256):
            w=toF(W2[i,j])
            if w==0: continue
            s=stat[N][j]
            if s==0: continue
            if s==1:
                for t in range(16): x[t]+=w*toF(Dnet[N]["W1"][j,t])
                c+=w*toF(Dnet[N]["b1"][j])
            else:
                cid,sc=D[N][j]
                g[cid]+=w*sc
        out.append((g,x,c))
    return out
EA=l2_expr("A"); EB=l2_expr("B")
u1=[max(F(0), k[1]+sum(abs(v) for v in k[0])) for k in key2cid]
def status2(E):
    st=[]
    for (g,x,c) in E:
        lo=c; hi=c
        for t in range(16):
            hi+=abs(x[t]); lo-=abs(x[t])
        for cid in range(nc):
            v=g[cid]
            if v>0: hi+=v*u1[cid]
            elif v<0: lo+=v*u1[cid]
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    return st
stA=status2(EA); stB=status2(EB)
mixedA=[i for i in range(256) if stA[i]==2]
mixedB=[j for j in range(256) if stB[j]==2]
# exact proportionality classes of the FULL L2 expressions
def canon(g,x,c):
    vec=tuple(g)+tuple(x)+(c,)
    lead=next((t for t in range(len(vec)) if vec[t]!=0),None)
    if lead is None: return None
    s=abs(vec[lead])
    return tuple(v/s for v in vec)
classes=defaultdict(lambda: defaultdict(list))
for N,E in [("A",EA),("B",EB)]:
    for i,(g,x,c) in enumerate(E):
        if N=="A" and stA[i]!=2: continue
        if N=="B" and stB[i]!=2: continue
        k=canon(g,x,c)
        if k is None: continue
        classes[k][N].append(i)
shared=[k for k in classes if classes[k]["A"] and classes[k]["B"]]
print("L2 mixed units: A",len(mixedA),"B",len(mixedB))
print("full-expression classes shared:",len(shared),"A-only:",sum(1 for k in classes if classes[k]["A"] and not classes[k]["B"]),"B-only:",sum(1 for k in classes if classes[k]["B"] and not classes[k]["A"]))
# for shared classes, compute ratio
shared_info=[]
for k in shared:
    iA=classes[k]["A"][0]; iB=classes[k]["B"][0]
    gi,xi,ci=EA[iA]; gj,xj,cj=EB[iB]
    # ratio from first nonzero of full vec of A
    vecA=tuple(gi)+tuple(xi)+(ci,)
    lead=next(t for t in range(len(vecA)) if vecA[t]!=0)
    r=gj[lead if lead<nc else 0]/gi[lead if lead<nc else 0] if lead<nc else None
    shared_info.append((iA,iB,r))
print("shared class count:",len(shared_info))
# check the 116 matched: were they full matches? earlier "matched" count was 121 (including always-on)
# list A mixed units NOT in any shared class
insharedA=set()
for k in shared:
    insharedA.update(classes[k]["A"])
notin=[i for i in mixedA if i not in insharedA]
print("A mixed units not in shared classes:",len(notin))
print("sample:",notin[:20])
