# WHY: concrete L2 correspondence analysis: g-part cosine matches, ratio estimates, and
# whether x-part residuals lie in the span of always-on L1 affine functions.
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
GA=np.array([[float(v) for v in g] for (g,x,c) in EA])
GB=np.array([[float(v) for v in g] for (g,x,c) in EB])
XA=np.array([[float(v) for v in x] for (g,x,c) in EA])
XB=np.array([[float(v) for v in x] for (g,x,c) in EB])
CA=np.array([float(c) for (g,x,c) in EA])
CB=np.array([float(c) for (g,x,c) in EB])
# status
u1=[max(0.0, float(k[1])+sum(abs(float(v)) for v in k[0])) for k in key2cid]
def status(G,X,C):
    st=[]
    for i in range(256):
        hi=C[i]; lo=C[i]
        hi+=np.abs(X[i]).sum(); lo-=np.abs(X[i]).sum()
        pos=G[i]>0; neg=G[i]<0
        hi+= (G[i][pos]*np.array(u1)[pos]).sum()
        lo+= (G[i][neg]*np.array(u1)[neg]).sum()
        st.append(0 if hi<=0 else (1 if lo>=0 else 2))
    return st
stA=status(GA,XA,CA); stB=status(GB,XB,CB)
mixedA=[i for i in range(256) if stA[i]==2]
mixedB=[j for j in range(256) if stB[j]==2]
print("mixed A:",len(mixedA),"mixed B:",len(mixedB))
# best g-part match for each A mixed unit
best=[]
for i in mixedA:
    gi=GA[i]
    nn=np.linalg.norm(gi)
    if nn==0:
        best.append((i,None,0)); continue
    sims=[]
    for j in mixedB:
        gj=GB[j]
        nm=np.linalg.norm(gj)
        if nm==0: continue
        cos=float(gi@gj/(nn*nm))
        sims.append((cos,j))
    sims.sort(reverse=True)
    best.append((i,sims[0][1],sims[0][0]))
simsvals=[b[2] for b in best]
print("best g-cos distribution: >0.999:",sum(1 for s in simsvals if s>0.999),
      "0.99-0.999:",sum(1 for s in simsvals if 0.99<s<=0.999),
      "0.9-0.99:",sum(1 for s in simsvals if 0.9<s<=0.99),
      "<0.9:",sum(1 for s in simsvals if s<=0.9))
# for A units with best cos ~1, check ratio and x-part residual
cnt=0
for i,j,cos in best:
    if cos>0.99999 and j is not None:
        gi=GA[i]; gj=GB[j]
        mask=gi!=0
        r=(gj[mask]/gi[mask])
        rmed=np.median(r)
        resid_g = gj - rmed*gi
        # x-part residual
        xres = XB[j]-rmed*XA[i]
        cres = CB[j]-rmed*CA[i]
        if np.max(np.abs(resid_g))<1e-6:
            cnt+=1
            if cnt<=6:
                print(f"A{i} ~ B{j} cos={cos:.6f} r={rmed:.4g} xpart residual norm={np.linalg.norm(xres):.4g} const resid={cres:.4g}")
print("A units with near-exact g-match:",cnt)
