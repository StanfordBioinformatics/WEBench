# WHY: build exact L2 expressions for both networks in terms of shared mixed L1 classes,
# x-parts (from always-on L1 units) and constants; then study the A<->B correspondence
# (full proportionality, g-part-only proportionality, and x-part differences).
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))

# L1 status
stat={}
for N in ["A","B"]:
    W1=Dnet[N]["W1"]; b1=Dnet[N]["b1"]
    s=np.abs(W1).sum(axis=1)
    st=[]
    for i in range(256):
        lo=toF(b1[i])-sum(abs(toF(W1[i,j])) for j in range(16))
        hi=toF(b1[i])+sum(abs(toF(W1[i,j])) for j in range(16))
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    stat[N]=st
    print(N,"L1 status:",{s:st.count(s) for s in [0,1,2]})

# mixed classes (shared)
key2cid={}; D={"A":{}, "B":{}}
for N in ["A","B"]:
    for i in range(256):
        if stat[N][i]!=2: continue
        coefs=[toF(Dnet[N]["W1"][i,j]) for j in range(16)]
        c=toF(Dnet[N]["b1"][i])
        lead=next((t for t in range(16) if coefs[t]!=0), None)
        s=abs(coefs[lead])
        key=(tuple(v/s for v in coefs), c/s)
        cid=key2cid.setdefault(key,len(key2cid))
        D[N][i]=(cid,s)
nc=len(key2cid)
print("shared mixed L1 classes:",nc)
# check +- pairs among classes
keys=list(key2cid.keys())
negpairs=[]
keyset={k:key2cid[k] for k in key2cid}
for k in key2cid:
    nk=(tuple(-v for v in k[0]), -k[1])
    if nk in key2cid: negpairs.append((key2cid[k],key2cid[nk]))
print("negative-proportional class pairs at L1:",len(negpairs)//2 if len(negpairs) else 0, negpairs[:6])

# always-on L1 units
onL1={N:[i for i in range(256) if stat[N][i]==1] for N in ["A","B"]}
print("always-on L1:",{N:onL1[N] for N in ["A","B"]})

# L2 expressions
def l2_expr(N):
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    out=[]
    for i in range(256):
        g=[F(0)]*nc; x=[F(0)]*16; c=toF(b2[i])
        for j in range(256):
            w=toF(W2[i,j])
            if w==0: continue
            st=stat[N][j]
            if st==0: continue
            if st==1:
                for t in range(16): x[t]+=w*toF(Dnet[N]["W1"][j,t])
                c+=w*toF(Dnet[N]["b1"][j])
            else:
                cid,s=D[N][j]
                g[cid]+=w*s
        out.append((g,x,c))
    return out
EA=l2_expr("A"); EB=l2_expr("B")
# L2 status by bounds (need u1 per class)
u1=[]
for k in key2cid.keys():
    hi=k[1]+sum(abs(v) for v in k[0])
    u1.append(max(F(0),hi))
def l2_status(N,exprs):
    st=[]
    for (g,x,c) in exprs:
        lo=c; hi=c
        for t in range(16):
            hi+=abs(x[t]); lo-=abs(x[t])
        for cid in range(nc):
            v=g[cid]
            if v>0: hi+=v*u1[cid]
            else: lo+=v*u1[cid]
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    return st
stA=l2_status("A",EA); stB=l2_status("B",EB)
print("L2 status A:",{s:stA.count(s) for s in [0,1,2]}," B:",{s:stB.count(s) for s in [0,1,2]})
# proportionality matching (full)
def canon(g,x,c):
    vec=tuple(g)+tuple(x)+(c,)
    lead=next((t for t in range(len(vec)) if vec[t]!=0),None)
    if lead is None: return None
    s=abs(vec[lead])
    return tuple(v/s for v in vec), 1 if vec[lead]>0 else -1
# for each A mixed L2 unit, find B mixed L2 units with positive-proportional full expr
cand=defaultdict(list)
for i in range(256):
    if stA[i]!=2: continue
    gi,xi,ci=EA[i]
    for j in range(256):
        if stB[j]!=2: continue
        gj,xj,cj=EB[j]
        # find ratio from first nonzero of (gi,xi,ci)
        r=None
        for t in range(nc):
            if gi[t]!=0:
                if gj[t]==0: break
                r=gj[t]/gi[t]; break
        if r is None:
            for t in range(16):
                if xi[t]!=0:
                    if xj[t]==0: break
                    r=xj[t]/xi[t]; break
        if r is None:
            if ci!=0 and cj!=0: r=cj/ci
        if r is None or r<=0: continue
        if all(gj[t]==r*gi[t] for t in range(nc)) and all(xj[t]==r*xi[t] for t in range(16)) and cj==r*ci:
            cand[i].append((j,r))
nmatch=sum(1 for i in cand if cand[i])
print("A mixed L2 units with >=1 full-proportional B partner:",nmatch,"of",stA.count(2))
# g-part-only proportionality
candg=defaultdict(list)
for i in range(256):
    if stA[i]!=2: continue
    gi,xi,ci=EA[i]
    if all(v==0 for v in gi): continue
    for j in range(256):
        if stB[j]!=2: continue
        gj,xj,cj=EB[j]
        r=None
        for t in range(nc):
            if gi[t]!=0:
                if gj[t]==0: break
                r=gj[t]/gi[t]; break
        if r is None or r<=0: continue
        if all(gj[t]==r*gi[t] for t in range(nc)):
            candg[i].append((j,r))
print("A mixed L2 units with g-part-proportional B partner:",sum(1 for i in candg if candg[i]))
import pickle
pickle.dump({"EA":EA,"EB":EB,"stA":stA,"stB":stB,"cand":dict(cand),"candg":dict(candg),
             "nc":nc,"u1":u1,"onL1":onL1},open("/work/l2x.pkl","wb"))
