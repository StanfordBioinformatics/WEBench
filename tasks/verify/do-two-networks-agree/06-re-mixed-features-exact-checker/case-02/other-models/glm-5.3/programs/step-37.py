# WHY: rerun the L2 matching analysis (fixed syntax)
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))
exprs={"A":[],"B":[]}
vlist=[("x",j) for j in range(16)]
for N in ["A","B"]:
    for i in range(256):
        e={("x",j):toF(Dnet[N]["W1"][i,j]) for j in range(16) if toF(Dnet[N]["W1"][i,j])!=0}
        exprs[N].append((e,toF(Dnet[N]["b1"][i])))
def l1_info(N):
    W1=Dnet[N]["W1"]; b1=Dnet[N]["b1"]
    s=np.abs(W1).sum(axis=1)
    return (b1+s<=0), (b1-s>=0)
dead={}; on={}
for N in ["A","B"]:
    dead[N],on[N]=l1_info(N)
key2cid={}; D={"A":{}, "B":{}}
for N in ["A","B"]:
    for i in range(256):
        if dead[N][i] or on[N][i]: continue
        e,c=exprs[N][i]
        lead=next(v for v in vlist if e.get(v,F(0))!=0)
        s=abs(e[lead])
        key=(tuple(e.get(v,F(0))/s for v in vlist), c/s)
        cid=key2cid.setdefault(key,len(key2cid))
        D[N][i]=(cid,s)
nc=len(key2cid)
u1={}
for key,cid in key2cid.items():
    cc=key[1]; coefs=key[0]
    hi=cc+sum(abs(x) for x in coefs)
    u1[cid]=max(F(0),hi)
res={}
for N in ["A","B"]:
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    P=[[F(0)]*nc for _ in range(256)]
    xp=[[F(0)]*16 for _ in range(256)]
    const=[F(0)]*256
    for i in range(256):
        cst=toF(b2[i])
        for j in range(256):
            w=toF(W2[i,j])
            if w==0: continue
            if dead[N][j]: continue
            if on[N][j]:
                e,c=exprs[N][j]
                for t in range(16): xp[i][t]+=w*e.get(("x",t),F(0))
                cst+=w*c
            else:
                cid,s=D[N][j]
                P[i][cid]+=w*s
        const[i]=cst
    res[N]=(P,xp,const)
    print(N,"L2 built")
PA,xpa,ca=res["A"]; PB,xpb,cb=res["B"]
l2stat={}
for N in ["A","B"]:
    P,xp,c=res[N]
    st=[]
    for i in range(256):
        hi=c[i]; lo=c[i]
        for t in range(16):
            hi+=abs(xp[i][t]); lo-=abs(xp[i][t])
        for cid in range(nc):
            v=P[i][cid]
            if v>0: hi+=v*u1[cid]
            else: lo+=v*u1[cid]
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    l2stat[N]=st
    print(N,"L2 status:", {s:st.count(s) for s in [0,1,2]})
def prop_vec(u,v):
    r=None
    for t in range(nc):
        if u[0][t]!=0:
            if v[0][t]==0: return None
            r=v[0][t]/u[0][t]; break
    if r is None:
        for t in range(16):
            if u[1][t]!=0:
                if v[1][t]==0: return None
                r=v[1][t]/u[1][t]; break
    if r is None:
        if u[2]==0 and v[2]==0: return None
        if u[2]==0 or v[2]==0: return None
        r=v[2]/u[2]
    if r<=0: return None
    if all(v[0][t]==r*u[0][t] for t in range(nc)) and all(v[1][t]==r*u[1][t] for t in range(16)) and v[2]==r*u[2]:
        return r
    return None
matched=[]; unmatchedA=[]; usedB=set()
for i in range(256):
    if l2stat["A"][i]!=2: continue
    u=(PA[i],xpa[i],ca[i])
    found=None
    for j in range(256):
        if l2stat["B"][j]!=2 or j in usedB: continue
        v=(PB[j],xpb[j],cb[j])
        r=prop_vec(u,v)
        if r is not None:
            found=(j,r); break
    if found: usedB.add(found[0]); matched.append((i,found[0],found[1]))
    else: unmatchedA.append(i)
unmatchedB=[j for j in range(256) if l2stat["B"][j]==2 and j not in usedB]
print("matched L2 pairs:",len(matched),"unmatchedA:",len(unmatchedA),"unmatchedB:",len(unmatchedB))
print("unmatchedA:",unmatchedA[:20])
print("unmatchedB:",unmatchedB[:20])
import pickle
pickle.dump({"matched":matched,"unmatchedA":unmatchedA,"unmatchedB":unmatchedB},open("/work/l2match.pkl","wb"))
