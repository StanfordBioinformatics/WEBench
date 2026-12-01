# WHY: identify always-on L1 units that are invisible (W2 column supported only on dead L2 rows),
# and test proportionality among always-on units across networks. Exact rational arithmetic.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))

# L1 status (exact)
stat={}
for N in ["A","B"]:
    st=[]
    for i in range(256):
        lo=toF(Dnet[N]["b1"][i])-sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        hi=toF(Dnet[N]["b1"][i])+sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    stat[N]=st

# mixed classes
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
u1=[None]*nc
for k,cid in key2cid.items():
    u1[cid]=max(F(0), k[1]+sum(abs(v) for v in k[0]))
onL1={N:[i for i in range(256) if stat[N][i]==1] for N in ["A","B"]}
deadL1={N:[i for i in range(256) if stat[N][i]==0] for N in ["A","B"]}
print("always-on A:",onL1["A"])
print("always-on B:",onL1["B"])

# L2 status and live rows
def l2_status(N):
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    st=[]
    for i in range(256):
        c=toF(b2[i]); lo=c; hi=c
        for j in range(256):
            w=toF(W2[i,j])
            if w==0: continue
            s=stat[N][j]
            if s==0: continue
            if s==1:
                for t in range(16):
                    v=w*toF(Dnet[N]["W1"][j,t])
                    hi+=abs(v); lo-=abs(v)
                cc=toF(Dnet[N]["b1"][j])
                hi+=w*cc; lo+=w*cc
            else:
                cid,sc=D[N][j]
                hi+=w*sc*u1[cid] if w>0 else 0
                lo+=w*sc*u1[cid] if w<0 else 0
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    return st
st2={N:l2_status(N) for N in ["A","B"]}
print("L2 status A:",{s:st2["A"].count(s) for s in [0,1,2]})
print("L2 status B:",{s:st2["B"].count(s) for s in [0,1,2]})

# junk detection: always-on L1 unit whose W2 column vanishes on all live L2 rows
for N in ["A","B"]:
    live=[i for i in range(256) if st2[N][i]!=0]
    print(f"== {N}: live L2 rows: {len(live)}")
    for j in onL1[N]:
        col=[toF(Dnet[N]["W2"][i,j]) for i in live]
        nz=[(live[t],col[t]) for t in range(len(live)) if col[t]!=0]
        print(f"   always-on L1 unit {j}: nonzero contributions to live L2 rows: {len(nz)}", nz[:6])
