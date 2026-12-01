# WHY: decompose L2 pre-activations into g[1]-part (from mixed L1 units, shared classes),
# x-part and constant (from always-on L1 units), exactly; match A/B units by g-part up to
# positive scale and inspect x-part discrepancies.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

Dnet = {N: {nm: W[N+"_"+nm] for nm in ["W1","b1","W2","b2","W3","b3","W4","b4"]} for N in ["A","B"]}
def toF(a): return F(float(a))

# L1 classes over mixed units (positive proportionality), plus always-on/dead identification
def l1_info(N):
    W1=Dnet[N]["W1"]; b1=Dnet[N]["b1"]
    s=np.abs(W1).sum(axis=1)
    dead=(b1+s<=0); on=(b1-s>=0)
    return dead, on
# build mixed classes
key2cid={}; D={"A":{}, "B":{}}  # unit -> (cid, scale)
vlist=[("x",j) for j in range(16)]
exprs={"A":[],"B":[]}
for N in ["A","B"]:
    for i in range(256):
        e={("x",j):toF(Dnet[N]["W1"][i,j]) for j in range(16) if toF(Dnet[N]["W1"][i,j])!=0}
        exprs[N].append((e,toF(Dnet[N]["b1"][i])))
dead={}; on={}
for N in ["A","B"]:
    dead[N],on[N]=l1_info(N)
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
print("mixed classes:",nc)
# per-network matrices: P (256 x nc) g-part; xpart (256x16); const (256)
res={}
for N in ["A","B"]:
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    P=np.zeros((256,nc),dtype=object); P[:,:]=F(0)
    xp=np.zeros((256,16),dtype=object); xp[:,:]=F(0)
    const=np.zeros(256,dtype=object); const[:]=F(0)
    for i in range(256):
        cst=toF(b2[i])
        for j in range(256):
            w=toF(W2[i,j])
            if w==0: continue
            if dead[N][j]: continue
            if on[N][j]:
                # always-on: substitute affine expr
                e,c=exprs[N][j]
                for t in range(16):
                    xp[i,t]+=w*e.get(("x",t),F(0))
                cst+=w*c
            else:
                cid,s=D[N][j]
                P[i,cid]+=w*s
        const[i]=cst
    res[N]=(P,xp,const)
    print(N,"L2 done")
# matching: for each A unit i (mixed at L2 by bounds), find B units with proportional (P,xp,const)
PA,xpa,ca=res["A"]; PB,xpb,cb=res["B"]
def prop_vec(u,v):
    # u,v: (P row, xp row, const); positive ratio r with v = r*u
    r=None
    for t in range(nc):
        if u[t]!=0:
            if v[t]==0: return None
            r=v[t]/u[t]; break
    if r is None:
        for t in range(16):
            if u[t]!=0:
                if v[t]==0: return None
                r=v[t]/u[t]; break
    if r is None:
        if u[nc]==0 and v[nc]==0: return None  # both zero expr
        if u[nc]==0 or v[nc]==0: return None
        r=v[nc]/u[nc]
    if r<=0: return None
    if all(v[t]==r*u[t] for t in range(nc)) and all(v[t]==r*u[t] for t in range(16)) and v[nc]==r*u[nc]:
        return r
    return None
# classify L2 units by bounds first
def l2_bounds(N):
    W2=Dnet[N]["W2"]; b2=Dnet[N]["b2"]
    P,xp,c=res[N]
    hi=np.array([c[i] for i in range(256)],dtype=object)
    lo=hi.copy()
    for i in range(256):
        for t in range(16):
            hi[i]+=abs(xp[i,t]); lo[i]-=abs(xp[i,t])
        # g-part bounds need u1; use crude: skip (we only need mixed-ness sign structure later)
    return lo,hi
# u1 per class
u1={}
for key,cid in key2cid.items():
    coefs={v:key[0][t] for t,v in enumerate(vlist) if key[0][t]!=0}
    cc=key[1]
    hi=cc+sum(abs(x) for x in coefs.values())
    u1[cid]=max(F(0),hi)
l2stat={}
for N in ["A","B"]:
    P,xp,c=res[N]
    st=[]
    for i in range(256):
        hi=c[i]; lo=c[i]
        for t in range(16):
            hi+=abs(xp[i,t]); lo-=abs(xp[i,t])
        for cid in range(nc):
            v=P[i,cid]
            if v>0: hi+=v*u1[cid]
            else: lo+=v*u1[cid]
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    l2stat[N]=st
    print(N,"L2 status counts:", {s:st.count(s) for s in [0,1,2]})
# match mixed L2 units across networks by full proportionality
matched=[]; unmatchedA=[]; unmatchedB=[]
usedB=set()
for i in range(256):
    if l2stat["A"][i]!=2: continue
    u=(list(PA[i]),list(xpa[i]),ca[i])
    found=None
    for j in range(256):
        if l2stat["B"][j]!=2 or j in usedB: continue
        v=(list(PB[j]),list(xpb[j]),cb[j])
        r=prop_vec(u,v)
        if r is not None:
            found=(j,r); break
    if found: usedB.add(found[0]); matched.append((i,found[0],found[1]))
    else: unmatchedA.append(i)
unmatchedB=[j for j in range(256) if l2stat["B"][j]==2 and j not in usedB]
print("matched L2 pairs:",len(matched),"unmatched A:",len(unmatchedA),"unmatched B:",len(unmatchedB))
np.save("/work/tmp.npy",np.array([0]))
import pickle
pickle.dump({"matched":matched,"unmatchedA":unmatchedA,"unmatchedB":unmatchedB},open("/work/l2match.pkl","wb"))
# for unmatched A units, find B unit with proportional P-part and compare x-parts
print("== sample unmatched A units and best B candidates by P-part =="")
