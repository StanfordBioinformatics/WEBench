# WHY: check the exact g-part match structure: for each A mixed L2 unit, find all B mixed L2 units
# with exactly proportional g-parts, and compare x-parts and constants exactly.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict
import pickle

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))
stat={}
for N in ["A","B"]:
    st=[]
    for i in range(256):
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
# exact g-part classes
gkey2cid={}; gmem=defaultdict(list)
for N,E in [("A",EA),("B",EB)]:
    for i,(g,x,c) in enumerate(E):
        if (N=="A" and stA[i]!=2) or (N=="B" and stB[i]!=2): continue
        lead=next((t for t in range(nc) if g[t]!=0),None)
        if lead is None: continue
        s=abs(g[lead])
        key=tuple(v/s for v in g)
        cid=gkey2cid.setdefault(key,len(gkey2cid))
        gmem[cid].append((N,i,s))
print("g-part classes (A/B mixed L2 units with nonzero g):",len(gmem))
dist=defaultdict(int)
for cid,mems in gmem.items():
    nA=sum(1 for m in mems if m[0]=="A"); nB=len(mems)-nA
    dist[(nA,nB)]+=1
print("dist:",dict(sorted(dist.items())))
# for classes with nA=nB=1, check x-part/const relation
same_x=0; diff_x=[]
for cid,mems in gmem.items():
    if len(mems)!=2: continue
    (N1,i1,s1),(N2,i2,s2)=mems
    g1,x1,c1=E if False else (EA[i1] if N1=="A" else EB[i1])
    g2,x2,c2=(EA[i2] if N2=="A" else EB[i2])
    if all(x2[t]==x1[t] for t in range(16)) and c2==c1: same_x+=1
    else: diff_x.append((cid,i1,i2))
print("classes with identical x-part & const:",same_x,"with differences:",len(diff_x))
print("sample diffs:",diff_x[:10])
