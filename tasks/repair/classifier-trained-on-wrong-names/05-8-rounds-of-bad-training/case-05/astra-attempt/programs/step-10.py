# WHY: Construct the repair from weight-only algebra and a shared-mode orthogonality constraint.
import numpy as np
from scipy.optimize import brentq

d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
bad=np.array([0,1,2,3,4,5,7,8,9])
good=np.array([6,10,11])
groups=[np.array([0,3,7,6]),np.array([4,8,9,10]),np.array([1,2,5,11])]
K=np.asarray(W["conv6_w"],dtype=np.float64).reshape(128,-1)
Uk,sk,_=np.linalg.svd(K,full_matrices=False)
r=8
Q=Uk[:,:r]
Q0=np.linalg.qr(Q-Q.mean(0,keepdims=True),mode="reduced")[0]
G0=Q0.T@K@K.T@Q0
t=B[good].mean(0)
drift=t-B[bad].mean(0)
dc=c[good].mean()-c[bad].mean()

def power_psd(X,p):
    v,R=np.linalg.eigh((X+X.T)*.5)
    if v.min()<=0:
        raise ValueError("nonpositive covariance")
    return (R*v**p)@R.T

def construct(alpha):
    # Rank-one shared-channel and bias shift.
    A0=A-alpha*np.outer(t,np.ones(128))
    bn=b-2.0*alpha*t
    # DC-preserving, half-strength covariance transport, rank eight.
    F=Q0.T@A0.T@A0@Q0
    G=G0*(np.trace(F)/np.trace(G0))
    Fhalf=power_psd(F,.5)
    T=power_psd(F,-.5)@power_psd(Fhalf@G@Fhalf,.5)@power_psd(F,-.5)
    Tp=power_psd(T,.5)
    An=A0+(A0@Q0)@(Tp-np.eye(r))@Q0.T
    # Retain only the shared label contrast supported by the unchanged backbone.
    H=np.linalg.qr(An@Q,mode="reduced")[0]
    ds=H@(H.T@drift)
    C=B.copy()
    C[bad]+=drift-ds
    cn=c.copy()
    cn[bad]+=dc
    C-=C.mean(0,keepdims=True)
    cn-=cn.mean()
    # Partial energy matching of each retained class to its three group peers.
    factors=[]
    for g in groups:
        peer=g[:3]; j=int(g[3])
        m=C[peer].mean(0)
        v=C[peer]-m
        w=C[j]-m
        ratio=2.0*np.mean(np.sum(v*v,axis=1))/np.dot(w,w)
        factor=float(np.clip(ratio**.25,.85,1.20))
        C[j]=m+factor*w
        cm=cn[peer].mean()
        cn[j]=cm+factor*(cn[j]-cm)
        factors.append(factor)
    C-=C.mean(0,keepdims=True)
    cn-=cn.mean()
    flag=C[good].mean(0)-C[bad].mean(0)
    coupling=float(flag@An.mean(1))
    return An,bn,C,cn,coupling,np.array(factors),ds,Tp

lo,hi=0.10,0.40
flo,fhi=construct(lo)[4],construct(hi)[4]
assert flo*fhi<0, (flo,fhi)
alpha=brentq(lambda z:construct(z)[4],lo,hi,xtol=1e-12)
An,bn,C,cn,coupling,factors,ds,Tp=construct(alpha)

D1=np.column_stack((An-A,bn-b))
P,s,Rt=np.linalg.svd(D1,full_matrices=False)
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((129,12),dtype=np.float64)
U1[:,:12]=P[:,:12]*np.sqrt(s[:12])
V1[:,:12]=Rt[:12].T*np.sqrt(s[:12])
D2=np.column_stack((C-B,cn-c))
U2=np.eye(12,dtype=np.float64)
V2=D2.T.copy()
np.savez("/work/answer.npz",U1=U1,V1=V1,U2=U2,V2=V2)
np.savez("/work/repair_design.npz",alpha=np.array(alpha),A=An,b=bn,B=C,c=cn,
         group_factors=factors,flag_supported=ds,transport=Tp,Q=Q,Q0=Q0)

np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("alpha:",alpha,"bias coefficient:",2*alpha)
print("within-group retained-label factors:",factors)
print("shared row-mean coupling:",coupling)
print("partial transport gains:",np.linalg.eigvalsh(Tp))
print("fc1 edit singular values:",s[:16])
print("fc1 discarded singular norm:",np.linalg.norm(s[12:]))
print("fc1 edit reconstruction max error:",np.max(np.abs(U1@V1.T-D1)))
print("fc1/fc2 edit norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("new fc1 singular values:",np.linalg.svd(An,compute_uv=False)[:12])
print("new fc2 centered row norms:",np.linalg.norm(C,axis=1))
print("new fc2 biases:",cn)
print("new fc2 row means:",C.mean(1))
print("finite:",all(np.isfinite(x).all() for x in (U1,V1,U2,V2)))
print("written /work/answer.npz")
