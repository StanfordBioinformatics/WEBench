# WHY: Implement the certificate check symbolically, grouping positive-proportional ReLUs and computing the exact output-expression difference.
import numpy as np, math, pickle
from functools import reduce

def iden(v):
    return max(float(x).as_integer_ratio()[1] for x in v.flat)
def inum(v,d):
    return np.array([int(float(x)*d) for x in v.flat],dtype=object).reshape(v.shape)
def qparams(l):
    d=max(iden(W[f"{N}_{t}{l}"]) for N in "AB" for t in "Wb")
    return d, {N:(inum(W[f"{N}_W{l}"],d),inum(W[f"{N}_b{l}"],d)) for N in "AB"}
def pre(l,H,D):
    d,P=qparams(l)
    Z={}
    for N in "AB":
        m,b=P[N]
        z=m@H[N]
        z[:,0]+=b*D
        Z[N]=z
    return Z,D*d
def bounds(row,lo,hi):
    r1,r2=row*lo,row*hi
    return sum(np.minimum(r1,r2)),sum(np.maximum(r1,r2))

lo=np.array([1]+[-1]*16,dtype=object)
hi=np.array([1]+[1]*16,dtype=object)
H={N:np.pad(np.eye(16,dtype=int),((0,0),(1,0))).astype(object) for N in "AB"}
ans={}
for N in "ab":
    for t in ["kind","group","scale"]:
        ans[N+"_"+t]=np.full((3,256),float(t=="scale"),dtype=np.float64)
D=1
E=[]; U=[]
for l in range(1,4):
    Z,D=pre(l,H,D)
    rg={}; e=[]; u=[]
    syms={}
    for N in "AB":
        syms[N]=[]
        K,G,S=(ans[N.lower()+"_"+t][l-1] for t in ("kind","group","scale"))
        for i,row in enumerate(Z[N]):
            L,R=bounds(row,lo,hi)
            if R<=0:
                K[i]=0
            elif L>=0:
                K[i]=1
            else:
                cf=reduce(math.gcd,row)
                key=tuple(v//cf for v in row)
                if key not in rg:
                    rg[key]=len(e)
                    e.append(key)
                    assert R%cf==0
                    u.append(R//cf)
                k=rg[key]
                K[i]=2; G[i]=k; S[i]=cf/D
                assert S[i]*D==cf and 1e-12<=S[i]<=1e12
                syms[N].append((i,k,cf))
    n=len(lo)
    for N in "AB":
        K=ans[N.lower()+"_kind"][l-1]
        h=np.zeros((256,n+len(e)),dtype=object)
        h[K==1,:n]=Z[N][K==1]
        for i,k,cf in syms[N]:
            h[i,n+k]=cf
        H[N]=h
        print(l,N,"kind counts",np.bincount(K.astype(int),minlength=3),"groups used",len(set(k for i,k,cf in syms[N])))
    print("denominator",D,"total groups",len(e),"largest g upper",max(u,default=0))
    E.append(e); U.append(u)
    lo=np.append(lo,np.array([0]*len(e),dtype=object))
    hi=np.append(hi,np.array(u,dtype=object))

Z,D=pre(4,H,D)
delta=(Z['A']-Z['B']).ravel()
print("output denominator",D,"nonzero coefficients",np.count_nonzero(delta),"of",len(delta))
print("first nonzero indexed difference coefficients",[(i,v/D) for i,v in enumerate(delta) if v][:40])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump((E,U,delta,D,ans),f)
if not any(delta):
    np.savez("/work/answer.npz",**ans,verdict=np.ones(1),x=np.zeros(16))
