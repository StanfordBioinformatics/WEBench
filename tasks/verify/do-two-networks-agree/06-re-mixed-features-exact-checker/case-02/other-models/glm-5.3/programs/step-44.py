# WHY: analyze unmatched L2 units: exact g-part residuals vs best partner, and whether
# they are junk (influence only dead/zero-W4 L3 units). Pure weight algebra, exact fractions.
from fractions import Fraction as F
import numpy as np
from collections import defaultdict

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
mixedA=[i for i in range(256) if stA[i]==2]; mixedB=[j for j in range(256) if stB[j]==2]
# exact full-expression classes among mixed units
cls=defaultdict(lambda: {"A":[], "B":[]})
for N,E in [("A",EA),("B",EB)]:
    for i in (mixedA if N=="A" else mixedB):
        g,x,c=E[i]
        vec=tuple(g)+tuple(x)+(c,)
        lead=next(t for t in range(len(vec)) if vec[t]!=0)
        s=abs(vec[lead])
        cls[tuple(v/s for v in vec)][N].append(i)
shared=[k for k in cls if cls[k]["A"] and cls[k]["B"]]
matchedA=set(); matchedB=set()
for k in shared:
    matchedA.update(cls[k]["A"]); matchedB.update(cls[k]["B"])
unA=[i for i in mixedA if i not in matchedA]
unB=[j for j in mixedB if j not in matchedB]
print("shared L2 classes:",len(shared),"matchedA:",len(matchedA),"unmatchedA:",len(unA),"unmatchedB:",len(unB))
# junk analysis for unmatched A units: which L3 units do they feed, and are those dead/zero-W4?
W3A=Dnet["A"]["W3"]; W4A=Dnet["A"]["W4"]
# L3 deadness by intervals (using L2 grouping): approximate with simple interval propagation
# For the junk test, use W4==0 or interval-dead L3 units
def l3_status(N):
    W3=Dnet[N]["W3"]; b3=Dnet[N]["b3"]
    st=[]
    for i in range(256):
        c=toF(b3[i]); lo=c; hi=c
        for j in range(256):
            w=toF(W3[i,j])
            if w==0: continue
            s=stat if False else None
            s2=(status2(EA) if N=="A" else status2(EB))[j]
            if s2==0: continue
            if s2==1:
                g,x,cc=(EA if N=="A" else EB)[j]
                for t in range(16):
                    v=w*x[t]; hi+=abs(v); lo-=abs(v)
                hi+=w*cc; lo+=w*cc
                for cid in range(nc):
                    v=w*g[cid]
                    if v>0: hi+=v*u1[cid]
                    elif v<0: lo+=v*u1[cid]
            else:
                # mixed L2 unit: use interval bounds on its expression
                g,x,cc=(EA if N=="A" else EB)[j]
                h2=cc; l2_=cc
                for t in range(16):
                    h2+=abs(w*x[t]); l2_-=abs(w*x[t])
                for cid in range(nc):
                    v=w*g[cid]
                    if v>0: h2+=v*u1[cid]
                    elif v<0: l2_+=v*u1[cid]
                hi+=h2; lo+=l2_
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    return st
st3A=l3_status("A"); st3B=l3_status("B")
print("L3 status A:",{s:st3A.count(s) for s in [0,1,2]},"B:",{s:st3B.count(s) for s in [0,1,2]})
junkA=0; nonjunkA=[]
for j in unA:
    col=[t for t in range(256) if toF(W3A[t,j])!=0]
    # relevant if feeds a live L3 unit with nonzero W4
    rel=[t for t in col if st3A[t]!=0 and toF(W4A[0,t])!=0]
    if not rel: junkA+=1
    else: nonjunkA.append((j,len(rel)))
print("unmatched A L2 units that are junk (no live+W4!=0 downstream):",junkA,"nonjunk:",len(nonjunkA), nonjunkA[:10])
junkB=0; nonjunkB=[]
W3B=Dnet["B"]["W3"]; W4B=Dnet["B"]["W4"]
for j in unB:
    col=[t for t in range(256) if toF(W3B[t,j])!=0]
    rel=[t for t in col if st3B[t]!=0 and toF(W4B[0,t])!=0]
    if not rel: junkB+=1
    else: nonjunkB.append((j,len(rel)))
print("unmatched B L2 units junk:",junkB,"nonjunk:",len(nonjunkB), nonjunkB[:10])
np.save("/work/step1.npy",np.array([1]))
