# WHY: careful L2 analysis: expressions in terms of shared L1 mixed classes (g-part),
# x-part and constant (from always-on L1 units). Match ALL live units across networks
# by exact proportionality; for unmatched, examine g-part matches and affine differences.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))

# L1 status
stat={}
for N in ["A","B"]:
    st=[]
    for i in range(256):
        lo=toF(Dnet[N]["b1"][i])-sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        hi=toF(Dnet[N]["b1"][i])+sum(abs(toF(Dnet[N]["W1"][i,j])) for j in range(16))
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    stat[N]=st
# shared mixed classes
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
u1=[max(F(0), k[1]+sum(abs(v) for v in k[0])) for k in key2cid]
# L2 expressions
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
# status of L2 units by bounds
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
print("L2 status A:",{s:stA.count(s) for s in [0,1,2]},"B:",{s:stB.count(s) for s in [0,1,2]})
# float vectors for prefilter
def fvec(E):
    return np.array([[float(v) for v in g]+[float(v) for v in x]+[float(c)] for (g,x,c) in E])
FA_=fvec(EA); FB_=fvec(EB)
liveA=[i for i in range(256) if stA[i]!=0]
liveB=[j for j in range(256) if stB[j]!=0]
def prop_exact(i,j):
    gi,xi,ci=EA[i]; gj,xj,cj=EB[j]
    r=None
    for t in range(nc):
        if gi[t]!=0:
            if gj[t]==0: return None
            r=gj[t]/gi[t]; break
    if r is None:
        for t in range(16):
            if xi[t]!=0:
                if xj[t]==0: return None
                r=xj[t]/xi[t]; break
    if r is None:
        if ci==0: return None
        if cj==0: return None
        r=cj/ci
    if r<=0: return None
    if all(gj[t]==r*gi[t] for t in range(nc)) and all(xj[t]==r*xi[t] for t in range(16)) and cj==r*ci:
        return r
    return None
matched={}; unmatchedA=[]
for i in liveA:
    best=None
    ui=FA_[i]; nzi=np.nonzero(ui)[0]
    for j in liveB:
        uj=FB_[j]
        r=None
        for t in nzi:
            if uj[t]!=0:
                r=uj[t]/ui[t]; break
        if r is None or r<=0: continue
        if np.allclose(uj, r*ui, rtol=1e-9, atol=1e-12):
            re=prop_exact(i,j)
            if re is not None:
                best=(j,re); break
    if best: matched[i]=best
    else: unmatchedA.append(i)
print("live A:",len(liveA),"matched:",len(matched),"unmatched:",len(unmatchedA))
unmatchedB=[j for j in liveB if j not in {v[0] for v in matched.values()}]
print("live B:",len(liveB),"unmatched B:",len(unmatchedB))
# for unmatched A units: g-part proportional partners?
gmatch=0; gpart_only=[]
for i in unmatchedA:
    gi,xi,ci=EA[i]
    if all(v==0 for v in gi): continue
    found=False
    for j in liveB:
        gj,xj,cj=EB[j]
        r=None
        for t in range(nc):
            if gi[t]!=0:
                if gj[t]==0: break
                r=gj[t]/gi[t]; break
        if r is None or r<=0: continue
        if all(gj[t]==r*gi[t] for t in range(nc)):
            found=True; gpart_only.append((i,j,r)); break
    if found: gmatch+=1
print("unmatched A with g-part-proportional B partner:",gmatch)
print("examples:",gpart_only[:5])
import pickle
pickle.dump({"EA":EA,"EB":EB,"stA":stA,"stB":stB,"matched":matched,"unmatchedA":unmatchedA,
             "unmatchedB":unmatchedB,"nc":nc,"u1":u1},open("/work/l2full.pkl","wb"))
